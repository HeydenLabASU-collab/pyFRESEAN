from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import MDAnalysis as mda
import numpy as np
from MDAnalysis.coordinates.memory import MemoryReader

from pyfresean.benchmark_keys import (
    BENCH_T_ASSEMBLE_UNIVERSE,
    BENCH_T_FRAME_PROCESSING,
    BENCH_T_MAPPING,
    BENCH_T_WRITE_OUTPUTS,
    finalize_cg_benchmark,
    new_cg_benchmark_timings,
)
from pyfresean.coarsegrain.aa_temperature import (
    AATemperature,
    temperature_from_mv2,
)
from pyfresean.coarsegrain.parallel import (
    frame_mapping_chunk,
    frame_mapping_workers,
    iter_selected_frames,
    map_bead_frames,
    run_chunks,
)
from pyfresean.exceptions import MissingBeadMassWarning, TopologyFormatWarning

if TYPE_CHECKING:
    from MDAnalysis.core.groups import AtomGroup

SUPPORTED_CG_METHODS = [
    "backbone-sidechain",
    "martini",
]

UniverseSource = Union[
    mda.Universe,
    str,
    Path,
    Tuple[Union[str, Path], Optional[Union[str, Path]]],
    Sequence[Union[str, Path]],
]


@dataclass
class CoarseGrainMap:
    """Maps coarse-grained beads to atoms in a source atom group.

    ``resids``, ``segids``, and ``chain_ids`` are the source residue
    number, segment name, and PDB chain ID of each bead. Beads from one
    source residue share those values.
    """

    bead_names: List[str]
    bead_masses: np.ndarray
    resindices: np.ndarray
    resids: np.ndarray
    resnames: List[str]
    segids: List[str]
    chain_ids: List[str]
    bead_types: List[str]
    atom_indices: List[np.ndarray]
    n_constraints: float = 0.0
    reference_frame: int = 0

    @property
    def n_beads(self) -> int:
        return len(self.bead_names)


MapSource = Union[CoarseGrainMap, str, Path]


class CoarseGrain:
    """Coarse-grain an all-atom atom group to COM beads.

    Parameters
    ----------
    atomgroup
        Source atoms to coarse-grain.
    n_constraints
        Number of constraints applied to atoms in the selection (default 0).
    method
        Coarse-graining scheme. ``"backbone-sidechain"`` maps each residue to a
        backbone COM bead and (except GLY/ACE/NME) a sidechain COM bead.
        ``"martini"`` follows Martini mapping (not yet implemented).
    """

    CG_METHODS = SUPPORTED_CG_METHODS

    BACKBONE_ATOM_NAMES = frozenset(
        {"CA", "C", "O", "N", "H", "HA", "H1", "H2", "H3", "OC1", "OC2"}
        # Current naming scheme is AMBER
        # Support for CHARMM terminal/backbone names (HT1–HT3, HN) not included yet; see issue note.
    )
    BACKBONE_ONLY_RESIDUES = frozenset({"ACE", "NME", "GLY"})
    ELEMENT_MASSES = {
        "H": 1.0080,
        "C": 12.011,
        "N": 14.007,
        "O": 15.999,
        "S": 32.070,
        "P": 30.973762,
    }

    def __init__(
        self,
        atomgroup: AtomGroup,
        n_constraints: float = 0.0,
        method: str = "backbone-sidechain",
    ):
        self.atomgroup = atomgroup
        self._n_constraints = n_constraints
        self._method = self._normalize_method(method)
        self._mapping: Optional[CoarseGrainMap] = None
        self._topology_universe: Optional[mda.Universe] = None
        self._scratch_universe: Optional[mda.Universe] = None
        self._memory_universe: Optional[mda.Universe] = None
        self._memory_n_frames: int = 0
        self._reference_frame: int = 0
        self.benchmark: Optional[dict[str, float]] = None
        # Per-frame source temperature, set by build_universe.
        self.aa_temperature: Optional[AATemperature] = None

    def _ensure_mapping(
        self, timings: Optional[dict[str, float]] = None
    ) -> CoarseGrainMap:
        if self._mapping is None:
            if timings is not None:
                t_mapping = time.perf_counter()
            trajectory = self.atomgroup.universe.trajectory
            if trajectory is not None:
                trajectory[self._reference_frame]
            self._mapping = self._build_mapping(
                self.atomgroup,
                self._n_constraints,
                self._method,
            )
            self._mapping.reference_frame = self._reference_frame
            if timings is not None:
                timings[BENCH_T_MAPPING] += time.perf_counter() - t_mapping
        return self._mapping

    @property
    def method(self) -> str:
        """Coarse-graining scheme used for this instance."""
        return self._method

    @property
    def reference_frame(self) -> int:
        """Trajectory frame used to build orientational reference data."""
        return self._reference_frame

    @staticmethod
    def _resolve_universe(source: UniverseSource) -> mda.Universe:
        """Build an MDAnalysis universe from a universe, path, or ``(top, traj)`` pair."""
        if isinstance(source, mda.Universe):
            return source
        if isinstance(source, (str, Path)):
            return mda.Universe(str(source))
        if isinstance(source, (tuple, list)):
            if not source or len(source) > 2:
                raise ValueError(
                    "expected a topology path or (topology, trajectory) pair, "
                    f"got sequence of length {len(source)}"
                )
            topology = str(source[0])
            if len(source) == 2 and source[1] is not None:
                return mda.Universe(topology, str(source[1]))
            return mda.Universe(topology)
        raise TypeError(
            "expected an MDAnalysis Universe, file path, or (topology, trajectory) pair; "
            f"got {type(source).__name__}"
        )

    def _apply_cg_map(self, cg_map: MapSource) -> None:
        if isinstance(cg_map, CoarseGrainMap):
            self._mapping = cg_map
            self._reference_frame = cg_map.reference_frame
            self._n_constraints = cg_map.n_constraints
            return
        mapping, method = self.load_mapping(cg_map)
        self._mapping = mapping
        self._method = method
        self._reference_frame = mapping.reference_frame
        self._n_constraints = mapping.n_constraints

    @classmethod
    def _normalize_method(cls, method: str) -> str:
        normalized = method.strip().lower().replace("_", "-")
        if normalized not in cls.CG_METHODS:
            supported = ", ".join(cls.CG_METHODS)
            raise ValueError(
                f"unsupported coarse-graining method {method!r}; "
                f"choose one of: {supported}"
            )
        return normalized

    @property
    def mapping(self) -> CoarseGrainMap:
        """Bead-to-atom mapping; built on first access."""
        return self._ensure_mapping()

    @classmethod
    def from_atomgroup(
        cls,
        atomgroup: AtomGroup,
        n_constraints: float = 0.0,
        method: str = "backbone-sidechain",
        reference: int = 0,
        timings: Optional[dict[str, float]] = None,
    ) -> CoarseGrain:
        trajectory = atomgroup.universe.trajectory
        if trajectory is not None:
            if reference < 0:
                raise ValueError(
                    "reference frame must be >= 0; " f"got {reference!r}"
                )
            try:
                trajectory[reference]
            except IndexError as exc:
                raise ValueError(
                    f"reference frame {reference} is out of range"
                ) from exc
            except (TypeError, AttributeError, NotImplementedError) as exc:
                if reference != 0:
                    raise ValueError(
                        "reference frame requires a trajectory that "
                        f"supports indexing; got {reference!r}"
                    ) from exc
        cg = cls(
            atomgroup=atomgroup, n_constraints=n_constraints, method=method
        )
        cg._reference_frame = reference
        cg._ensure_mapping(timings=timings)
        return cg

    @classmethod
    def from_cg_map(
        cls,
        atomgroup: AtomGroup,
        map_path: Union[str, Path],
    ) -> CoarseGrain:
        """Build a :class:`CoarseGrain` from a saved mapping file."""
        mapping, method = cls.load_mapping(map_path)
        cg = cls(
            atomgroup=atomgroup,
            n_constraints=mapping.n_constraints,
            method=method,
        )
        cg._reference_frame = mapping.reference_frame
        cg._mapping = mapping
        return cg

    @staticmethod
    def _mapping_to_npz_dict(
        mapping: CoarseGrainMap,
        method: str,
    ) -> dict[str, np.ndarray]:
        data: dict[str, np.ndarray] = {
            "method": np.array(method),
            "n_constraints": np.array(mapping.n_constraints),
            "reference_frame": np.array(mapping.reference_frame),
            "bead_masses": mapping.bead_masses,
            "resindices": mapping.resindices,
            "resids": np.asarray(mapping.resids, dtype=np.int32),
            "bead_names": np.array(mapping.bead_names, dtype=object),
            "resnames": np.array(mapping.resnames, dtype=object),
            "segids": np.array(mapping.segids, dtype=object),
            "chain_ids": np.array(mapping.chain_ids, dtype=object),
            "bead_types": np.array(mapping.bead_types, dtype=object),
            "n_beads": np.array(mapping.n_beads),
        }
        for bead_idx in range(mapping.n_beads):
            data[f"atom_indices_{bead_idx}"] = mapping.atom_indices[bead_idx]
        return data

    @classmethod
    def load_mapping(
        cls,
        map_path: Union[str, Path],
    ) -> Tuple[CoarseGrainMap, str]:
        """Load a :class:`CoarseGrainMap` and method name from an ``.npz`` file."""
        with np.load(str(map_path), allow_pickle=True) as archive:
            n_beads = int(archive["n_beads"])
            method = str(archive["method"])
            bead_names = list(archive["bead_names"])
            resnames = list(archive["resnames"])
            bead_types = list(archive["bead_types"])
            resindices = np.asarray(archive["resindices"], dtype=np.int32)
            # Maps written before residue identity was stored, numbered
            # residues from 1 as resindex + 1 and had no chain.
            if "resids" in archive.files:
                resids = np.asarray(archive["resids"], dtype=np.int32)
            else:
                resids = resindices + 1
            if "segids" in archive.files:
                segids = [str(segid) for segid in archive["segids"]]
            else:
                segids = [""] * n_beads
            if "chain_ids" in archive.files:
                chain_ids = [str(chain_id) for chain_id in archive["chain_ids"]]
            else:
                chain_ids = [""] * n_beads
            atom_indices: List[np.ndarray] = []
            for bead_idx in range(n_beads):
                atom_indices.append(
                    np.asarray(
                        archive[f"atom_indices_{bead_idx}"], dtype=np.int64
                    )
                )
            mapping = CoarseGrainMap(
                bead_names=bead_names,
                bead_masses=np.asarray(
                    archive["bead_masses"], dtype=np.float64
                ),
                resindices=resindices,
                resids=resids,
                resnames=resnames,
                segids=segids,
                chain_ids=chain_ids,
                bead_types=bead_types,
                atom_indices=atom_indices,
                n_constraints=float(archive["n_constraints"]),
                reference_frame=int(archive["reference_frame"]),
            )
        return mapping, method

    def save_mapping(self, map_path: Union[str, Path]) -> CoarseGrainMap:
        """Write :attr:`mapping` to an ``.npz`` file and return it."""
        mapping = self._ensure_mapping()
        data = self._mapping_to_npz_dict(mapping, self.method)
        np.savez_compressed(str(map_path), **data)
        return mapping

    @classmethod
    def _warn_topology_format(cls, topology_path: str | Path) -> None:
        if cls._uses_top_file(topology_path):
            return
        warnings.warn(
            "output_top uses a format that may not store bead masses on reload; "
            "use .top or .itp to preserve masses.",
            TopologyFormatWarning,
            stacklevel=4,
        )

    @classmethod
    def cg_universe(
        cls,
        aa: UniverseSource,
        select: str = "all",
        n_constraints: float = 0.0,
        method: str = "backbone-sidechain",
        start: Optional[int] = None,
        stop: Optional[int] = None,
        step: Optional[int] = None,
        frames: Optional[Iterable[int]] = None,
        output_cg_trajectory: Optional[str] = None,
        output_cg_topology: Optional[str] = None,
        in_memory: bool = True,
        reference: int = 0,
        output_cg_map: Optional[str] = None,
        output_aa_temperature: Optional[str] = None,
        benchmark: bool = False,
        parallel: Optional[Mapping[str, Mapping[str, int]]] = None,
    ) -> Tuple[CoarseGrain, mda.Universe]:
        """Build a coarse-grained universe from all-atom input.

        Parameters
        ----------
        aa
            All-atom input as an MDAnalysis :class:`~MDAnalysis.core.universe.Universe`,
            a topology file path, or ``(topology, trajectory)``.
        select
            Atom selection applied before coarse-graining.
        n_constraints
            Stored on the mapping for downstream FRESEAN (default 0).
        method
            Coarse-graining scheme (``"backbone-sidechain"`` or ``"martini"``).
        output_cg_trajectory
            If set, write the CG trajectory (``.trr``, ``.xtc``, ...).
        output_cg_topology
            If set, write the CG topology. ``.top`` / ``.itp`` store bead masses;
            other formats trigger a :class:`~pyfresean.exceptions.TopologyFormatWarning`.
        in_memory
            If ``False``, write each finished chunk to ``output_cg_topology``
            and ``output_cg_trajectory`` without holding the full CG
            trajectory in RAM (both outputs required).
        reference
            Trajectory frame index stored on the mapping (default first frame).
            Bead membership does not depend on coordinates.
        output_cg_map
            If set, write :attr:`CoarseGrain.mapping` to an ``.npz`` file.
        output_aa_temperature
            If set, write :attr:`CoarseGrain.aa_temperature` to an ``.npz``
            file. Needs source velocities; raises ``ValueError`` otherwise.
        benchmark
            If ``True``, record wall times for the major coarse-graining phases
            on :attr:`CoarseGrain.benchmark`.
        parallel
            Optional phase dict. The only phase is ``frame_mapping``.
            ``n_workers`` is the number of mapping processes (default 1).
            ``chunk`` is how many frames are read and mapped together
            (default 512). The trajectory is read forward in this process
            and its length is not required. ``n_workers`` above 1 maps
            each chunk in a process pool, with at most that many chunks
            in flight, and keeps results in frame order. Transforms
            already registered on the trajectory run during that read::

                parallel={"frame_mapping": {"n_workers": 4, "chunk": 128}}

            This pool is separate from MDAnalysis analysis backends and
            from FRESEAN ``parallel=``. There is no ``n_jobs`` or
            ``omp_threads`` entry.

        Returns
        -------
        cg
            :class:`CoarseGrain` built from the selected atoms (for mapping,
            back-mapping, and PLUMED export).
        universe
            Coarse-grained MDAnalysis universe.
        """
        u_aa = cls._resolve_universe(aa)

        atomgroup = u_aa.select_atoms(select)
        if len(atomgroup) == 0:
            raise ValueError(f"selection {select!r} matched no atoms")
        timings = new_cg_benchmark_timings() if benchmark else None
        cg = cls.from_atomgroup(
            atomgroup,
            n_constraints=n_constraints,
            method=method,
            reference=reference,
            timings=timings,
        )
        if output_cg_topology is not None:
            cls._warn_topology_format(output_cg_topology)
        u_cg = cg.build_universe(
            start=start,
            stop=stop,
            step=step,
            frames=frames,
            output_cg_trajectory=output_cg_trajectory,
            output_cg_topology=output_cg_topology,
            in_memory=in_memory,
            output_cg_map=output_cg_map,
            output_aa_temperature=output_aa_temperature,
            benchmark=benchmark,
            timings=timings,
            parallel=parallel,
        )
        return cg, u_cg

    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()

    @classmethod
    def _is_backbone_only(cls, resname: str) -> bool:
        return cls._strip(resname) in cls.BACKBONE_ONLY_RESIDUES

    @classmethod
    def _is_backbone_atom(cls, atom_name: str) -> bool:
        return cls._strip(atom_name) in cls.BACKBONE_ATOM_NAMES

    @classmethod
    def _guess_mass_from_name(cls, atom_name: str) -> float:
        """Guess atomic mass from the first character of ``atom_name``."""
        element = cls._strip(atom_name)[0].upper()
        try:
            return cls.ELEMENT_MASSES[element]
        except KeyError as exc:
            raise ValueError(
                f"cannot guess mass for atom name {atom_name!r}; "
                f"set masses on the atom group or add the element to ELEMENT_MASSES"
            ) from exc

    def _atom_masses(self) -> np.ndarray:
        """Return per-atom masses, guessing from atom names when missing."""
        return self._resolved_masses(self.atomgroup)

    @classmethod
    def _resolved_masses(cls, atomgroup: AtomGroup) -> np.ndarray:
        masses = np.asarray(atomgroup.masses, dtype=np.float64).copy()
        missing = ~np.isfinite(masses) | (masses <= 0.0)
        if np.any(missing):
            for idx in np.where(missing)[0]:
                masses[idx] = cls._guess_mass_from_name(atomgroup.names[idx])
        return masses

    @classmethod
    def _build_mapping(
        cls,
        atomgroup: AtomGroup,
        n_constraints: float = 0.0,
        method: str = "backbone-sidechain",
    ) -> CoarseGrainMap:
        method = cls._normalize_method(method)
        if method == "backbone-sidechain":
            return cls._build_backbone_sidechain_mapping(
                atomgroup, n_constraints
            )
        if method == "martini":
            return cls._build_martini_mapping(atomgroup, n_constraints)
        supported = ", ".join(cls.CG_METHODS)
        raise ValueError(
            f"unsupported coarse-graining method {method!r}; choose: {supported}"
        )

    @classmethod
    def _build_backbone_sidechain_mapping(
        cls,
        atomgroup: AtomGroup,
        n_constraints: float = 0.0,
    ) -> CoarseGrainMap:
        masses = cls._resolved_masses(atomgroup)
        bead_names: List[str] = []
        bead_masses: List[float] = []
        resindices: List[int] = []
        resids: List[int] = []
        resnames: List[str] = []
        segids: List[str] = []
        chain_ids: List[str] = []
        bead_types: List[str] = []
        atom_indices: List[np.ndarray] = []

        for residue in atomgroup.residues:
            res_atoms = residue.atoms & atomgroup
            if len(res_atoms) == 0:
                continue

            back_idx: List[int] = []
            side_idx: List[int] = []
            backbone_only = cls._is_backbone_only(residue.resname)

            for atom in res_atoms:
                local_idx = int(np.where(atomgroup.indices == atom.index)[0][0])
                if backbone_only or cls._is_backbone_atom(atom.name):
                    back_idx.append(local_idx)
                else:
                    side_idx.append(local_idx)

            resid = int(residue.resid)
            chain_id, segid = cls._source_chain_and_segid(residue)
            resname = cls._strip(residue.resname)
            resindex = int(residue.resindex)

            if back_idx:
                bead_names.append("BACK")
                bead_masses.append(float(np.sum(masses[back_idx])))
                resindices.append(resindex)
                resids.append(resid)
                resnames.append(resname)
                segids.append(segid)
                chain_ids.append(chain_id)
                bead_types.append("BACK")
                atom_indices.append(np.asarray(back_idx, dtype=np.int64))

            if side_idx:
                bead_names.append("SIDE")
                bead_masses.append(float(np.sum(masses[side_idx])))
                resindices.append(resindex)
                resids.append(resid)
                resnames.append(resname)
                segids.append(segid)
                chain_ids.append(chain_id)
                bead_types.append("SIDE")
                atom_indices.append(np.asarray(side_idx, dtype=np.int64))

        if not bead_names:
            raise ValueError("atom group produced no coarse-grained beads")

        return CoarseGrainMap(
            bead_names=bead_names,
            bead_masses=np.asarray(bead_masses, dtype=np.float64),
            resindices=np.asarray(resindices, dtype=np.int32),
            resids=np.asarray(resids, dtype=np.int32),
            resnames=resnames,
            segids=segids,
            chain_ids=chain_ids,
            bead_types=bead_types,
            atom_indices=atom_indices,
            n_constraints=n_constraints,
        )

    @classmethod
    def _build_martini_mapping(
        cls,
        atomgroup: AtomGroup,
        n_constraints: float = 0.0,
    ) -> CoarseGrainMap:
        raise NotImplementedError(
            "Martini coarse-graining (method='martini') is not implemented yet."
        )

    @staticmethod
    def _source_chain_and_segid(residue) -> Tuple[str, str]:
        """Chain ID and segment name copied onto the coarse-grained residue.

        Both are copied as MDAnalysis loaded them. A missing chain stays
        blank. A missing segment name stays blank, and MDAnalysis's
        ``SYSTEM`` segment is kept.
        """
        try:
            raw = str(residue.atoms.chainIDs[0]).strip()
        except AttributeError:
            raw = ""
        chain = raw if len(raw) == 1 and raw.isalnum() else ""
        try:
            segid = str(residue.segid).strip()
        except AttributeError:
            segid = ""
        return chain, segid

    @staticmethod
    def _residue_layout(
        mapping: CoarseGrainMap,
    ) -> Tuple[np.ndarray, List[str], np.ndarray, List[str], List[str]]:
        """Compact source residues in bead order.

        ``resindex`` groups beads of one source residue. It is not a
        residue number, and it is not assumed to start at 0, so a
        selection does not invent empty leading residues.
        """
        first_bead: dict[int, int] = {}
        for bead_idx, resindex in enumerate(mapping.resindices):
            key = int(resindex)
            if key not in first_bead:
                first_bead[key] = bead_idx
        order = list(first_bead)
        row = {key: i for i, key in enumerate(order)}
        atom_resindex = np.array(
            [row[int(resindex)] for resindex in mapping.resindices],
            dtype=np.int32,
        )
        resnames = [mapping.resnames[first_bead[key]] for key in order]
        resids = np.array(
            [int(mapping.resids[first_bead[key]]) for key in order],
            dtype=np.int32,
        )
        segids = [str(mapping.segids[first_bead[key]]) for key in order]
        chain_ids = [str(mapping.chain_ids[first_bead[key]]) for key in order]
        return atom_resindex, resnames, resids, segids, chain_ids

    @staticmethod
    def _segment_index(
        segids: List[str],
    ) -> Tuple[int, np.ndarray, Optional[List[str]]]:
        """Segment count, residue-to-segment index, and segment names.

        All-blank segment names stay one unnamed segment.
        """
        if not any(segids):
            return 1, np.zeros(len(segids), dtype=np.int32), None
        lookup: dict[str, int] = {}
        order: List[str] = []
        residue_segindex: List[int] = []
        for segid in segids:
            if segid not in lookup:
                lookup[segid] = len(order)
                order.append(segid)
            residue_segindex.append(lookup[segid])
        return (
            len(order),
            np.asarray(residue_segindex, dtype=np.int32),
            order,
        )

    def map_positions(self, positions: np.ndarray) -> np.ndarray:
        coords = np.asarray(positions)
        if coords.ndim != 2 or coords.shape[-1] != 3:
            raise ValueError(
                "expected positions shape (n_atoms, 3), " f"got {coords.shape}"
            )
        bead_indices, masses = self._bead_task_arrays()
        bead_pos, _velocities = map_bead_frames(
            coords[None, ...],
            None,
            bead_indices,
            masses,
        )
        return np.asarray(bead_pos[0], dtype=np.float64)

    def map_velocities(self, velocities: np.ndarray) -> np.ndarray:
        return self.map_positions(velocities)

    def _create_cg_universe(self, n_frames: int) -> mda.Universe:
        """Build a new CG universe shell (topology + optional MemoryReader).

        Residue numbers, chain IDs, and segment names come from the source
        residue. A source residue numbered 3 stays 3.
        """
        mapping = self._ensure_mapping()
        n_beads = mapping.n_beads
        (
            atom_resindex,
            resnames,
            resids,
            segids,
            chain_ids,
        ) = self._residue_layout(mapping)
        n_residues = len(resids)
        n_segments, residue_segindex, segment_segids = self._segment_index(
            segids
        )

        u = mda.Universe.empty(
            n_atoms=n_beads,
            n_residues=n_residues,
            n_segments=n_segments,
            atom_resindex=atom_resindex,
            residue_segindex=residue_segindex,
            trajectory=n_frames > 0,
            velocities=n_frames > 0,
            n_frames=max(n_frames, 1) if n_frames > 0 else 1,
        )
        u.add_TopologyAttr("masses")
        u.add_TopologyAttr("names")
        u.add_TopologyAttr("resnames")
        u.add_TopologyAttr("resids")

        u.atoms.masses = mapping.bead_masses
        u.atoms.names = np.array(mapping.bead_names, dtype=object)
        u.residues.resnames = np.array(resnames, dtype=object)
        u.residues.resids = resids
        if segment_segids is not None:
            u.add_TopologyAttr("segids")
            u.segments.segids = np.array(segment_segids, dtype=object)
        if any(chain_ids):
            u.add_TopologyAttr("chainIDs")
            u.atoms.chainIDs = np.array(
                [chain_ids[int(resindex)] for resindex in atom_resindex],
                dtype=object,
            )

        if n_frames > 0:
            positions = np.zeros((n_frames, n_beads, 3), dtype=np.float32)
            velocities = np.zeros((n_frames, n_beads, 3), dtype=np.float32)
            u.trajectory = MemoryReader(positions, velocities=velocities)
        return u

    def empty_cg_universe(self, n_frames: int = 0) -> mda.Universe:
        """Return a CG universe with bead topology and optional trajectory slots.

        Topology-only (``n_frames=0``), single-frame scratch (``n_frames=1``),
        and repeated in-memory builds with the same frame count reuse cached
        universes on this :class:`CoarseGrain` instance.
        """
        self._ensure_mapping()
        if n_frames == 0:
            if self._topology_universe is None:
                self._topology_universe = self._create_cg_universe(n_frames=0)
            return self._topology_universe
        if n_frames == 1:
            if self._scratch_universe is None:
                self._scratch_universe = self._create_cg_universe(n_frames=1)
            return self._scratch_universe
        if (
            self._memory_universe is not None
            and self._memory_n_frames == n_frames
        ):
            return self._memory_universe
        self._memory_universe = self._create_cg_universe(n_frames=n_frames)
        self._memory_n_frames = n_frames
        return self._memory_universe

    def _bead_masses_trusted(self, universe: mda.Universe) -> bool:
        """Return whether ``universe`` already has usable CG bead masses."""
        mapping = self._ensure_mapping()
        masses = np.asarray(universe.atoms.masses, dtype=np.float64)
        expected = np.asarray(mapping.bead_masses, dtype=np.float64)
        if masses.shape != expected.shape:
            return False
        if not np.all(np.isfinite(masses)) or not np.all(masses > 0.0):
            return False
        return bool(np.allclose(masses, expected, rtol=1e-4, atol=1e-4))

    def _restore_bead_masses(self, universe: mda.Universe) -> None:
        """Set bead masses from the mapping when the topology does not provide them."""
        if self._bead_masses_trusted(universe):
            return
        mapping = self._ensure_mapping()
        warnings.warn(
            "CG bead masses are missing or unreliable on the loaded topology; "
            "restoring them from the coarse-grain mapping.",
            MissingBeadMassWarning,
            stacklevel=3,
        )
        universe.atoms.masses = mapping.bead_masses

    @staticmethod
    def _topology_coord_path(topology_path: str | Path) -> Path:
        return Path(topology_path).with_suffix(".gro")

    @staticmethod
    def _uses_top_file(topology_path: str | Path) -> bool:
        return Path(topology_path).suffix.lower() in {".top", ".itp"}

    def _write_top_file(self, universe: mda.Universe, path: str) -> None:
        """Write a minimal ``.top`` file with explicit bead masses."""
        mapping = self._ensure_mapping()
        lines = [
            ";",
            "; pyFRESEAN coarse-grained topology",
            ";",
            "",
            "[ defaults ]",
            "; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ",
            "  1   2   no   1.0   1.0",
            "",
            "[ atomtypes ]",
            "; name bond-type mass charge ptype sigma epsilon",
            "  CG   1   1.0   0.0   A   0.0   0.0",
            "",
            "[ moleculetype ]",
            "; name nrexcl",
            "  CGmol 1",
            "",
            "[ atoms ]",
            "; nr type resnr residue atom cgnr charge mass",
        ]
        for bead_idx in range(mapping.n_beads):
            resnr = int(mapping.resids[bead_idx])
            resname = mapping.resnames[bead_idx]
            atomname = mapping.bead_names[bead_idx]
            mass = float(mapping.bead_masses[bead_idx])
            lines.append(
                f"  {bead_idx + 1:5d} CG {resnr:5d} {resname:>5} {atomname:>4} "
                f"{bead_idx + 1:5d} 0.0 {mass:12.6f}"
            )
        lines.extend(
            [
                "",
                "[ system ]",
                "CG",
                "",
                "[ molecules ]",
                "CGmol 1",
                "",
            ]
        )
        Path(path).write_text("\n".join(lines), encoding="utf-8")

    def _load_cg_universe_from_disk(
        self,
        output_top: str,
        output_traj: str,
    ) -> mda.Universe:
        if self._uses_top_file(output_top):
            # Load topology from .top and coordinates from the trajectory only.
            # Passing the companion .gro as well makes MDAnalysis treat it as an
            # extra first frame (len = 1 + n_traj), duplicating frame 0.
            u = mda.Universe(
                output_top,
                output_traj,
                topology_format="ITP",
            )
            self._restore_bead_masses(u)
            return u
        u = mda.Universe(output_top, output_traj)
        self._restore_bead_masses(u)
        return u

    def write_topology(self, universe: mda.Universe, path: str) -> None:
        """Write CG topology (``.top``, ``.pdb``, ``.gro``, ...) from the first frame.

        ``.top`` / ``.itp`` also write a companion ``.gro`` with first-frame positions.
        """
        if len(universe.trajectory):
            universe.trajectory[0]
        if self._uses_top_file(path):
            gro_path = self._topology_coord_path(path)
            universe.atoms.write(str(gro_path))
            self._write_top_file(universe, path)
            return
        universe.atoms.write(path)

    def write_trajectory(
        self,
        universe: mda.Universe,
        path: str,
        dimensions: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> None:
        """Write CG trajectory (``.trr``, ``.xtc``, ...) — format from extension."""
        with mda.Writer(path, n_atoms=universe.atoms.n_atoms) as writer:
            for frame_idx, _ts in enumerate(universe.trajectory):
                if dimensions is not None and dimensions[frame_idx] is not None:
                    universe.trajectory.ts.dimensions = dimensions[frame_idx]
                writer.write(universe.atoms)

    def _iter_frames(self, start, stop, step, frames):
        """Yield each selected frame with the reader already on it.

        An explicit ``frames`` sequence is read by index. Otherwise the
        trajectory is walked forward. Neither path calls ``len``.
        """
        trajectory = self.atomgroup.universe.trajectory
        if frames is not None:
            for frame in frames:
                trajectory[int(frame)]
                yield int(frame)
            return
        yield from iter_selected_frames(trajectory, start, stop, step)

    def _iter_chunks(self, start, stop, step, frames, chunk: int):
        """Read up to ``chunk`` frames and yield one stacked array.

        Each yield is ``(positions, velocities, dims, frame_ids)``, where
        ``frame_ids`` holds the source trajectory index of every frame.
        """
        trajectory = self.atomgroup.universe.trajectory
        atoms = self.atomgroup
        chunk_pos = None
        chunk_vel = None
        dims: list = []
        ids: list = []
        filled = 0
        for _frame in self._iter_frames(start, stop, step, frames):
            coords = np.asarray(atoms.positions, dtype=np.float64)
            has_vel = bool(trajectory.ts.has_velocities)
            if chunk_pos is None:
                chunk_pos = np.empty(
                    (chunk, coords.shape[0], 3), dtype=np.float64
                )
                chunk_vel = np.empty_like(chunk_pos) if has_vel else None
            chunk_pos[filled] = coords
            if chunk_vel is not None:
                chunk_vel[filled] = atoms.velocities
            box = trajectory.ts.dimensions
            dims.append(
                None
                if box is None
                else np.asarray(box, dtype=np.float32).copy()
            )
            ids.append(int(_frame))
            filled += 1
            if filled == chunk:
                yield (
                    chunk_pos,
                    chunk_vel,
                    dims,
                    np.asarray(ids, dtype=np.int64),
                )
                chunk_pos = None
                chunk_vel = None
                dims = []
                ids = []
                filled = 0
        if filled and chunk_pos is not None:
            velocities = (
                None if chunk_vel is None else chunk_vel[:filled].copy()
            )
            yield (
                chunk_pos[:filled].copy(),
                velocities,
                dims,
                np.asarray(ids, dtype=np.int64),
            )

    def _chunk_tasks(
        self,
        start,
        stop,
        step,
        frames,
        chunk: int,
        temp_record: Optional[list] = None,
    ):
        """Yield mapping tasks for each chunk of source frames.

        When ``temp_record`` is a list, each chunk appends
        ``(frame_ids, mv2)`` to it. ``mv2`` is the per-frame
        ``sum_i m_i |v_i|**2`` over the source atoms, or ``None`` when
        the source has no velocities. The generator runs in this
        process, so the record is in frame order.
        """
        bead_indices, masses = self._bead_task_arrays()
        for positions, velocities, dimensions, frame_ids in self._iter_chunks(
            start, stop, step, frames, chunk
        ):
            if temp_record is not None:
                mv2 = None
                if velocities is not None:
                    mv2 = np.sum(
                        masses[None, :, None] * velocities**2, axis=(1, 2)
                    )
                temp_record.append((frame_ids, mv2))
            yield {
                "positions": positions,
                "velocities": velocities,
                "dimensions": dimensions,
                "bead_indices": bead_indices,
                "masses": masses,
            }

    def _store_aa_temperature(self, temp_record: list) -> None:
        """Set :attr:`aa_temperature` from the per-chunk record of one build."""
        if not temp_record or any(mv2 is None for _, mv2 in temp_record):
            self.aa_temperature = None
            return
        frame_ids = np.concatenate([ids for ids, _ in temp_record])
        mv2 = np.concatenate([values for _, values in temp_record])
        mapping = self._ensure_mapping()
        n_atoms = self.atomgroup.n_atoms
        n_constraints = float(mapping.n_constraints)
        self.aa_temperature = AATemperature(
            temperatures=temperature_from_mv2(
                mv2, 3.0 * n_atoms - n_constraints
            ),
            frame_ids=frame_ids,
            n_atoms=n_atoms,
            n_constraints=n_constraints,
        )

    def _chunks_to_disk(
        self,
        tasks,
        n_workers: int,
        output_top: str,
        output_traj: str,
        timings: Optional[dict[str, float]],
    ) -> mda.Universe:
        scratch = self.empty_cg_universe(n_frames=1)
        state = {"writer": None, "index": 0}

        def consume(result) -> None:
            if state["writer"] is None:
                state["writer"] = mda.Writer(
                    output_traj, n_atoms=scratch.atoms.n_atoms
                )
            bead_pos, bead_vel, dims = result
            for i in range(bead_pos.shape[0]):
                self._write_one_cg_frame(
                    state["writer"],
                    scratch,
                    state["index"],
                    output_top,
                    bead_pos[i],
                    None if bead_vel is None else bead_vel[i],
                    dims[i],
                )
                state["index"] += 1

        try:
            run_chunks(
                tasks,
                n_workers,
                consume,
                consume_is_write=True,
                timings=timings,
            )
        finally:
            writer = state["writer"]
            if writer is not None:
                writer.close()
        if state["index"] == 0:
            return self.empty_cg_universe(n_frames=0)
        if timings is not None:
            t_assemble = time.perf_counter()
        universe = self._load_cg_universe_from_disk(output_top, output_traj)
        if timings is not None:
            timings[BENCH_T_ASSEMBLE_UNIVERSE] += (
                time.perf_counter() - t_assemble
            )
        return universe

    def _chunks_to_memory(
        self,
        tasks,
        n_workers: int,
        timings: Optional[dict[str, float]],
        *,
        keep_dimensions: bool,
    ):
        pos_parts = []
        vel_parts = []
        dimensions_list: list = []
        has_velocities = None

        def consume(result) -> None:
            nonlocal has_velocities
            bead_pos, bead_vel, dims = result
            if has_velocities is None:
                has_velocities = bead_vel is not None
            pos_parts.append(np.asarray(bead_pos, dtype=np.float32))
            if has_velocities:
                vel_parts.append(np.asarray(bead_vel, dtype=np.float32))
            if keep_dimensions:
                dimensions_list.extend(dims)

        run_chunks(
            tasks,
            n_workers,
            consume,
            consume_is_write=False,
            timings=timings,
        )
        if not pos_parts:
            return None
        positions = (
            pos_parts[0]
            if len(pos_parts) == 1
            else np.concatenate(pos_parts, axis=0)
        )
        velocities = None
        if has_velocities:
            velocities = (
                vel_parts[0]
                if len(vel_parts) == 1
                else np.concatenate(vel_parts, axis=0)
            )
        return positions, velocities, dimensions_list, bool(has_velocities)

    def _fill_scratch_frame(
        self,
        scratch: mda.Universe,
        positions: np.ndarray,
        velocities: Optional[np.ndarray],
        dimensions: Optional[np.ndarray],
    ) -> None:
        ts = scratch.trajectory[0]
        ts.positions = np.asarray(positions, dtype=np.float32)
        if velocities is not None:
            ts.velocities = np.asarray(velocities, dtype=np.float32)
        if dimensions is not None:
            ts.dimensions = dimensions

    def _write_one_cg_frame(
        self,
        writer,
        scratch: mda.Universe,
        out_index: int,
        output_top: str,
        positions: np.ndarray,
        velocities: Optional[np.ndarray],
        dimensions: Optional[np.ndarray],
    ) -> None:
        """Write one coarse-grained frame. Topology is written on frame 0."""
        self._fill_scratch_frame(scratch, positions, velocities, dimensions)
        if out_index == 0:
            if self._uses_top_file(output_top):
                gro_path = self._topology_coord_path(output_top)
                scratch.atoms.write(str(gro_path))
                self._write_top_file(scratch, output_top)
            else:
                self._warn_topology_format(output_top)
                scratch.atoms.write(output_top)
        writer.write(scratch.atoms)

    def _write_cg_outputs(
        self,
        output_cg_map: Optional[str] = None,
        output_aa_temperature: Optional[str] = None,
    ) -> None:
        if output_cg_map is not None:
            self.save_mapping(output_cg_map)
        if output_aa_temperature is not None:
            if self.aa_temperature is None:
                raise ValueError(
                    "output_aa_temperature needs source velocities, but "
                    "the source trajectory has none"
                )
            self.aa_temperature.save(output_aa_temperature)

    def _finish_cg_outputs(
        self,
        output_cg_map: Optional[str],
        output_aa_temperature: Optional[str],
        temp_record: list,
    ) -> None:
        """Store the source temperature, then write the requested files."""
        self._store_aa_temperature(temp_record)
        self._write_cg_outputs(output_cg_map, output_aa_temperature)

    def _bead_task_arrays(self):
        mapping = self._ensure_mapping()
        masses = np.asarray(self._atom_masses(), dtype=np.float64)
        bead_indices = [
            np.asarray(indices, dtype=np.int64)
            for indices in mapping.atom_indices
        ]
        return bead_indices, masses

    def build_universe(
        self,
        start: Optional[int] = None,
        stop: Optional[int] = None,
        step: Optional[int] = None,
        frames: Optional[Iterable[int]] = None,
        output_cg_trajectory: Optional[str] = None,
        output_cg_topology: Optional[str] = None,
        in_memory: bool = True,
        output_cg_map: Optional[str] = None,
        output_aa_temperature: Optional[str] = None,
        benchmark: bool = False,
        timings: Optional[dict[str, float]] = None,
        parallel: Optional[Mapping[str, Mapping[str, int]]] = None,
    ) -> mda.Universe:
        """Build a CG universe from the source atom group already on this instance.

        Prefer :meth:`cg_universe` when starting from all-atom file paths.

        Parameters
        ----------
        benchmark
            If ``True``, record wall times on :attr:`CoarseGrain.benchmark`.
            Keys: ``bench_t_mapping``, ``bench_t_frame_processing``,
            ``bench_t_write_outputs``, ``bench_t_assemble_universe``, and
            ``bench_t_cg_total``.
        timings
            Optional timing dict populated when benchmarking. When omitted and
            ``benchmark=True``, a new dict is created on this instance.
        parallel
            See :meth:`cg_universe`. ``frame_mapping`` sets ``n_workers``
            and ``chunk``. Omit it to map groups of 512 frames here.
        """
        if benchmark and timings is None:
            timings = new_cg_benchmark_timings()
        self._ensure_mapping(timings=timings)
        n_proc = frame_mapping_workers(parallel)
        chunk = frame_mapping_chunk(parallel)
        temp_record: list = []
        tasks = self._chunk_tasks(
            start, stop, step, frames, chunk, temp_record=temp_record
        )

        if not in_memory:
            if output_cg_trajectory is None or output_cg_topology is None:
                raise ValueError(
                    "in_memory=False requires both output_cg_trajectory and "
                    "output_cg_topology"
                )
            universe = self._chunks_to_disk(
                tasks,
                n_proc,
                output_cg_topology,
                output_cg_trajectory,
                timings,
            )
            if timings is not None:
                t_write = time.perf_counter()
            self._finish_cg_outputs(
                output_cg_map, output_aa_temperature, temp_record
            )
            if timings is not None:
                timings[BENCH_T_WRITE_OUTPUTS] += time.perf_counter() - t_write
                self.benchmark = finalize_cg_benchmark(timings)
            return universe

        mapped = self._chunks_to_memory(
            tasks,
            n_proc,
            timings,
            keep_dimensions=output_cg_trajectory is not None,
        )
        if mapped is None:
            if timings is not None:
                t_write = time.perf_counter()
            self._finish_cg_outputs(
                output_cg_map, output_aa_temperature, temp_record
            )
            if timings is not None:
                timings[BENCH_T_WRITE_OUTPUTS] += time.perf_counter() - t_write
                self.benchmark = finalize_cg_benchmark(timings)
            return self.empty_cg_universe(n_frames=0)

        positions, velocities, dimensions_list, has_velocities = mapped
        if timings is not None:
            t_assemble = time.perf_counter()
        n_frames = len(positions)
        u = self.empty_cg_universe(n_frames=n_frames)
        pos_array = np.asarray(positions, dtype=np.float32)
        for frame_idx, ts in enumerate(u.trajectory):
            ts.positions = pos_array[frame_idx]
            if has_velocities:
                ts.velocities = np.asarray(
                    velocities[frame_idx], dtype=np.float32
                )
        if timings is not None:
            timings[BENCH_T_ASSEMBLE_UNIVERSE] += (
                time.perf_counter() - t_assemble
            )
            t_write = time.perf_counter()
        if output_cg_topology is not None:
            self._warn_topology_format(output_cg_topology)
            self.write_topology(u, output_cg_topology)
        if output_cg_trajectory is not None:
            self.write_trajectory(
                u, output_cg_trajectory, dimensions=dimensions_list
            )
        self._finish_cg_outputs(
            output_cg_map, output_aa_temperature, temp_record
        )
        if timings is not None:
            timings[BENCH_T_WRITE_OUTPUTS] += time.perf_counter() - t_write
            self.benchmark = finalize_cg_benchmark(timings)
        return u

    def backmap_modes(self, cg_vectors: np.ndarray) -> np.ndarray:
        """Expand a coarse-grained mass-weighted mode onto atoms.

        ``cg_vectors`` use the same scaling as FRESEAN eigenvectors. Bead
        component ``u_b`` is ``sqrt(M_b)`` times that bead's Cartesian
        direction. Atom ``i`` receives ``u_i = u_b * sqrt(m_i / M_b)``,
        which keeps that scaling and gives every atom in the bead the
        same Cartesian direction.
        """
        mapping = self._ensure_mapping()
        if cg_vectors.ndim == 1:
            cg_vectors = cg_vectors.reshape(mapping.n_beads, 3)
        if cg_vectors.shape != (mapping.n_beads, 3):
            raise ValueError(
                f"expected cg_vectors shape ({mapping.n_beads}, 3), "
                f"got {cg_vectors.shape}"
            )

        masses = self._atom_masses()
        n_atoms = self.atomgroup.n_atoms
        aa_vectors = np.zeros((n_atoms, 3), dtype=np.float64)
        for bead_idx, indices in enumerate(mapping.atom_indices):
            if len(indices) == 0:
                continue
            bead_mass = float(np.sum(masses[indices]))
            if bead_mass <= 0.0:
                raise ValueError(f"bead {bead_idx} has non-positive total mass")
            weights = np.sqrt(masses[indices] / bead_mass)[:, np.newaxis]
            aa_vectors[indices] = cg_vectors[bead_idx] * weights
        return aa_vectors
