from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from pnpl.datasets.libribrain2025.semantic_vectors import LibriBrainSemanticVectors


class LibriBrainSemanticVectorsFlexible(LibriBrainSemanticVectors):
    """LibriBrain semantic dataset with optional separate semantic-vector root.

    This lets us keep serialized H5 files in a read-only canonical dataset tree
    while reading semantic-vector NPZs from a writable mirror.
    """

    def __init__(self, *args, semantic_data_path: str | None = None, **kwargs):
        self._t5_elf_sidecar = {}
        self.semantic_data_path = (
            os.path.abspath(os.path.expanduser(semantic_data_path))
            if semantic_data_path
            else None
        )
        super().__init__(*args, **kwargs)

    @staticmethod
    def _is_t5_elf_embedding_type(embedding_type: str) -> bool:
        et = str(embedding_type).upper().replace("-", "_")
        return et in {"T5", "T5_ELF", "T5_SMALL", "T5_SMALL_ELF"}

    @staticmethod
    def _direct_sidecar_embedding_keys(embedding_type: str) -> tuple[str, ...] | None:
        et = str(embedding_type).upper().replace("-", "_")
        return {
            "MINILM": ("embeddings_minilm", "minilm_embeddings", "semantic_vectors", "input_embeddings"),
            "MINI_LM": ("embeddings_minilm", "minilm_embeddings", "semantic_vectors", "input_embeddings"),
            "SBERT": ("embeddings_sbert", "sbert_embeddings", "embeddings_minilm", "embeddings", "semantic_vectors", "input_embeddings"),
            "SENTENCE_TRANSFORMERS": (
                "embeddings_sentence_transformers",
                "sentence_transformers_embeddings",
                "embeddings_minilm",
                "embeddings",
                "semantic_vectors",
                "input_embeddings",
            ),
        }.get(et)

    @staticmethod
    def _text_key(data: np.lib.npyio.NpzFile) -> str:
        for key in ("lexical_element", "sentence", "sentences", "text"):
            if key in data.files:
                return key
        raise KeyError(f"Missing text key in sidecar; keys={data.files}")

    @staticmethod
    def _sample_key(subject, session, task, run, onset, offset, sentence) -> tuple:
        return (
            str(subject),
            str(session),
            str(task),
            str(run),
            int(onset),
            int(offset),
            str(sentence),
        )

    def load_semantic_vectors(self, subject, session, task, run, set_name: str = "sentences"):
        direct_keys = self._direct_sidecar_embedding_keys(self.embedding_type)
        if not self._is_t5_elf_embedding_type(self.embedding_type) and direct_keys is None:
            return super().load_semantic_vectors(subject, session, task, run, set_name)

        if direct_keys is not None:
            events_path = self._get_events_path(subject, session, task, run, "semantic_vectors")
            print("events_path", events_path)
            with np.load(events_path, allow_pickle=True) as data:
                label_key = next((key for key in direct_keys if key in data.files), None)
                if label_key is None:
                    raise KeyError(
                        f"Missing sidecar embedding key for {self.embedding_type}; "
                        f"tried {direct_keys}, keys={data.files}"
                    )
                required = {"start_times", "end_times", "set"}
                missing = sorted(required - set(data.keys()))
                if missing:
                    raise KeyError(f"Missing sidecar keys {missing} in {events_path}")

                sets_raw = data["set"]
                sets_norm = np.array(
                    [
                        str(s, "utf-8") if isinstance(s, (bytes, bytearray)) else str(s)
                        for s in sets_raw
                    ],
                    dtype=object,
                )
                sets_norm = np.char.lower(sets_norm.astype(str))
                if isinstance(set_name, (list, tuple, set)):
                    keep = np.isin(sets_norm, [str(s).lower() for s in set_name])
                else:
                    keep = sets_norm == str(set_name).lower()
                if int(keep.sum()) == 0:
                    raise ValueError(f"No rows match set == {set_name!r} in {events_path}.")

                embeddings = data[label_key][keep].astype(np.float32)
                start_times = data["start_times"][keep]
                end_times = data["end_times"][keep]
                lexical_element = data[self._text_key(data)][keep]

            start_samp = np.rint(start_times * self.sfreq).astype(int)
            if self.segment_ms is None:
                end_samp = np.rint(end_times * self.sfreq).astype(int)
            else:
                end_samp = start_samp + self._fixed_win_len
            return embeddings, start_samp, end_samp, lexical_element

        events_path = self._get_events_path(subject, session, task, run, "semantic_vectors")
        print("events_path", events_path)
        data = np.load(events_path, allow_pickle=True)
        required = {
            "t5_latents",
            "t5_attention_mask",
            "t5_input_ids",
            "start_times",
            "end_times",
            "set",
        }
        missing = sorted(required - set(data.keys()))
        if missing:
            raise KeyError(
                f"Missing T5 ELF keys {missing} in {events_path}. "
                f"Run utils/generate_t5_elf_semantic_vectors.py first."
            )

        sets_raw = data["set"]
        sets_norm = np.array(
            [
                str(s, "utf-8") if isinstance(s, (bytes, bytearray)) else str(s)
                for s in sets_raw
            ],
            dtype=object,
        )
        sets_norm = np.char.lower(sets_norm.astype(str))
        if isinstance(set_name, (list, tuple, set)):
            keep = np.isin(sets_norm, [str(s).lower() for s in set_name])
        else:
            keep = sets_norm == str(set_name).lower()
        if int(keep.sum()) == 0:
            raise ValueError(f"No rows match set == {set_name!r} in {events_path}.")

        latents = data["t5_latents"][keep].astype(np.float32)
        masks = data["t5_attention_mask"][keep].astype(np.float32)
        input_ids = data["t5_input_ids"][keep].astype(np.int64)
        start_times = data["start_times"][keep]
        end_times = data["end_times"][keep]
        lexical_element = (
            data["lexical_element"][keep]
            if "lexical_element" in data
            else np.array([""] * int(keep.sum()), dtype=object)
        )

        start_samp = np.rint(start_times * self.sfreq).astype(int)
        if self.segment_ms is None:
            end_samp = np.rint(end_times * self.sfreq).astype(int)
        else:
            end_samp = start_samp + self._fixed_win_len

        for i, sentence in enumerate(lexical_element):
            key = self._sample_key(
                subject,
                session,
                task,
                run,
                start_samp[i],
                end_samp[i],
                sentence,
            )
            self._t5_elf_sidecar[key] = {
                "t5_attention_mask": masks[i],
                "t5_input_ids": input_ids[i],
            }

        return latents, start_samp, end_samp, lexical_element

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        if not self._is_t5_elf_embedding_type(self.embedding_type):
            return item
        if len(item) < 3 or not isinstance(item[2], dict):
            return item

        data, label, info = item
        onset = int(float(info["onset"]))
        offset = onset + int(info.get("segment_length", 0))
        key = self._sample_key(
            info.get("subject"),
            info.get("session"),
            info.get("task"),
            info.get("run"),
            onset,
            offset,
            info.get("sentence", ""),
        )
        sidecar = self._t5_elf_sidecar.get(key)
        if sidecar is None:
            raise KeyError(f"Missing T5 sidecar for sample key {key}")

        info = dict(info)
        info["t5_attention_mask"] = torch.tensor(
            sidecar["t5_attention_mask"], dtype=torch.float32
        )
        info["t5_input_ids"] = torch.tensor(sidecar["t5_input_ids"], dtype=torch.long)
        return [data, torch.tensor(label, dtype=torch.float32), info]

    def _get_events_path(
        self,
        subject: str,
        session: str,
        task: str,
        run: str,
        event_type: str = "events",
        semantic_vectors_variant: str | None = None,
    ) -> str:
        if event_type == "semantic_vectors" and self.semantic_data_path:
            fname = f"sub-{subject}_ses-{session}_task-{task}_run-{run}_semantic_vectors"
            if semantic_vectors_variant:
                fname += f"_{semantic_vectors_variant}"
            fname += ".npz"
            return os.path.join(
                self.semantic_data_path,
                task,
                "derivatives",
                "events",
                fname,
            )
        return super()._get_events_path(
            subject=subject,
            session=session,
            task=task,
            run=run,
            event_type=event_type,
            semantic_vectors_variant=semantic_vectors_variant,
        )

    def _calculate_standardization_params(self):
        """Compute channel stats without mutating read-only source H5 files.

        The upstream LibriBrain implementation caches `channel_means` and
        `channel_stds` back into the serialized H5s using `r+`. That fails for
        LibriBrain2/TheMoth because the canonical dataset tree is read-only.
        """
        cache_path = self._channel_stats_cache_path()
        if cache_path is not None and cache_path.exists():
            cached = np.load(cache_path, allow_pickle=True)
            self.channel_means = cached["channel_means"].astype(np.float64)
            self.channel_stds = cached["channel_stds"].astype(np.float64)
            self.broadcasted_stds = np.tile(
                self.channel_stds, (self.points_per_sample, 1)
            ).T
            self.broadcasted_means = np.tile(
                self.channel_means, (self.points_per_sample, 1)
            ).T
            print(f"[channel_stats_cache] loaded {cache_path}", flush=True)
            return

        n_samples = []
        means = []
        stds = []
        for run_key in self.run_keys:
            subject, session, task, run = run_key
            with h5py.File(self._ids_to_h5_path(subject, session, task, run), "r") as f:
                hdf_dataset = f["data"]
                data = hdf_dataset[:, :]

                if "channel_means" in hdf_dataset.attrs and "channel_stds" in hdf_dataset.attrs:
                    channel_means = hdf_dataset.attrs["channel_means"]
                    channel_stds = hdf_dataset.attrs["channel_stds"]
                else:
                    channel_means = np.mean(data, axis=1)
                    channel_stds = np.std(data, axis=1)

            n_samples.append(data.shape[1])
            means.append(channel_means)
            stds.append(channel_stds)

        means = np.array(means)
        stds = np.array(stds)
        n_samples = np.array(n_samples)
        self.channel_stds, self.channel_means = self._accumulate_stds(
            means, stds, n_samples
        )
        self.broadcasted_stds = np.tile(
            self.channel_stds, (self.points_per_sample, 1)
        ).T
        self.broadcasted_means = np.tile(
            self.channel_means, (self.points_per_sample, 1)
        ).T
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
            np.savez_compressed(
                str(tmp_path),
                channel_means=np.asarray(self.channel_means, dtype=np.float64),
                channel_stds=np.asarray(self.channel_stds, dtype=np.float64),
                run_keys=np.array(self.run_keys, dtype=object),
            )
            saved_path = Path(str(tmp_path) + ".npz")
            if saved_path.exists():
                saved_path.replace(cache_path)
            elif tmp_path.exists():
                tmp_path.replace(cache_path)
            else:
                raise FileNotFoundError(
                    f"Expected channel stats cache temp file {tmp_path} or {saved_path}"
                )
            print(f"[channel_stats_cache] wrote {cache_path}", flush=True)

    def _channel_stats_cache_path(self) -> Path | None:
        cache_root = os.environ.get("LIBRIBRAIN_CHANNEL_STATS_CACHE")
        if not cache_root:
            return None
        key_payload = {
            "data_path": os.path.abspath(os.path.expanduser(getattr(self, "data_path", ""))),
            "preprocessing_str": getattr(self, "preprocessing_str", None),
            "run_keys": [list(item) for item in getattr(self, "run_keys", [])],
            "points_per_sample": int(getattr(self, "points_per_sample", 0)),
            "sfreq": float(getattr(self, "sfreq", 0.0)),
        }
        digest = hashlib.sha1(
            json.dumps(key_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:20]
        return Path(cache_root).expanduser() / f"libribrain_channel_stats_{digest}.npz"
