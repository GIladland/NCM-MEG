import os
import warnings
import numpy as np
import re
import pandas as pd
import h5py
import torch
from pnpl.datasets.libribrain2025.base import LibriBrainBase


class LibriBrainSemanticVectors(LibriBrainBase):

    def     __init__(
        self,
        data_path: str,
        partition: str | None = None,
        preprocessing_str: str | None = "bads+headpos+sss+notch+bp+ds",
        tmin: float = 0.0,
        tmax: float = 0.5,
        include_run_keys: list[str] = [],
        exclude_run_keys: list[str] = [],
        exclude_tasks: list[str] = [],
        standardize: bool = True,
        clipping_boundary: float | None = 10,
        channel_means: np.ndarray | None = None,
        channel_stds: np.ndarray | None = None,
        include_info: bool = False,
        oversample_silence_jitter: int = 0,
        preload_files: bool = False,
        jitter_augmentation: bool = False,
        set: str = "sentences",
        embedding_type: str = "SONAR",
        segment_ms: int | None = 3000,
        semantic_vectors_variant: str | None = None,
    ):
        """
        data_path: path to serialized dataset.
        preprocessing_str: Preprocessing string in the file name. Indicates Preprocessing steps applied to the data.
        tmin: start time of the sample in seconds in reference to the onset of the phoneme.
        tmax: end time of the sample in seconds in reference to the onset of the phoneme.
        standardize: Whether to standardize the data. Uses channel_means and channel_stds if provided. Otherwise it calculates mean and std for each channel of the dataset.
        clipping_boundary: Min and max values to clip the data by.
        channel_means: Standardize using these channel means.
        channel_stds: Standardize using these channel stds.
        include_info: Whether to include info dict in the output. Info dict contains dataset name, subject, session, task, run, onset time of the sample, and full phoneme label that indicates if a phoneme is at the onset or offset of a word.
        oversample_silence_jitter: Over sample silence by this factor.
        preload_files: If true start parallel downloads of all sessions and runs into data_path. Otherwise it will download files as they are needed.
        jitter_augmentation: If True, adds ±10% jittered MEG samples to each sentence for augmentation.
        load_level: One of {"sentences", "words", "both"}. Controls which events to load.
        load_words: (Deprecated) If provided, True -> "words", False -> "sentences". Kept for backward compatibility.
        embedding_type: Which embeddings to load from the NPZ ('SONAR' -> key 'embeddings', 'E5' -> key 'e5_embeddings', 'GTR_T5' -> key 'gtr_t5_embeddings').
        segment_ms: Fixed window length in milliseconds. None means use variable-length windows from data.
        semantic_vectors_variant: Optional suffix for the semantic vectors filename. Example: "with_gtr_t5" loads
          ..._semantic_vectors_with_gtr_t5.npz instead of ..._semantic_vectors.npz.

        returns Channels x Time
        """
        super().__init__(
            data_path=data_path,
            partition=partition,
            preprocessing_str=preprocessing_str,
            tmin=tmin,
            tmax=tmax,
            include_run_keys=include_run_keys,
            exclude_run_keys=exclude_run_keys,
            exclude_tasks=exclude_tasks,
            standardize=standardize,
            clipping_boundary=clipping_boundary,
            channel_means=channel_means,
            channel_stds=channel_stds,
            include_info=include_info,
            preload_files=preload_files
        )

        self.embedding_type = embedding_type
        self.semantic_vectors_variant = semantic_vectors_variant

        self.jitter_augmentation = jitter_augmentation
        # Backward compatibility shim
        self.set = set

        # Fixed window length (ms). None -> use original variable end_times
        self.segment_ms = int(segment_ms) if segment_ms is not None else None
        self._fixed_win_len = (
            int(round(self.sfreq * (self.segment_ms / 1000.0)))
            if self.segment_ms is not None else None
        )

        if not os.path.exists(data_path):
            raise ValueError(f"Path {data_path} does not exist.")

        self.samples = []
        self.durations = []
        run_keys_missing = []
        self.run_keys = []
        for run_key in self.intended_run_keys:
            try:
                subject, session, task, run = run_key
                semantic_vectors, onsets, offsets, sentences = self.load_semantic_vectors(
                    subject, session, task, run, self.set)
                for semantic_vector, onset, offset, sentence in zip(semantic_vectors, onsets, offsets, sentences):
                    duration = float(offset - onset)
                    sample = (subject, session, task, run, onset, offset, semantic_vector, sentence)
                    self.samples.append(sample)
                    self.durations.append(duration)
                    if self.jitter_augmentation:
                        jitter_fraction = 0.2  # 20% shift
                        jitter_amount = int(duration * jitter_fraction)

                        # # Jittered backward
                        # jittered_onset_b = max(0, onset - jitter_amount)
                        # jittered_offset_b = jittered_onset_b + duration
                        # sample_b = (subject, session, task, run, jittered_onset_b, jittered_offset_b, semantic_vector, sentence)
                        # self.samples.append(sample_b)
                        # self.durations.append(duration)

                        # Jittered forward
                        jittered_onset_f = onset + jitter_amount
                        jittered_offset_f = jittered_onset_f + duration
                        sample_f = (subject, session, task, run, jittered_onset_f, jittered_offset_f, semantic_vector, sentence)
                        self.samples.append(sample_f)
                        self.durations.append(duration)
                self.run_keys.append(run_key)
            except FileNotFoundError:
                run_keys_missing.append(run_key)
                warnings.warn(
                    f"File not found for run key {run_key}. Skipping")
                continue

        assert len(self.samples) == len(self.durations), "Samples and durations misaligned — possible shuffle detected."

        if len(run_keys_missing) > 0:
            warnings.warn(
                f"Run keys {run_keys_missing} not found in dataset. Present run keys: {self.run_keys}")

        if len(self.samples) == 0:
            raise ValueError("No samples found.")

        if (self.standardize and channel_means is None and channel_stds is None):
            self._calculate_standardization_params()
        elif (self.standardize and (channel_means is not None and channel_stds is not None)):
            self.channel_means = channel_means
            self.channel_stds = channel_stds
            self.broadcasted_stds = np.tile(
                self.channel_stds, (self.points_per_sample, 1)).T
            self.broadcasted_means = np.tile(
                self.channel_means, (self.points_per_sample, 1)).T

    import numpy as np

    def load_semantic_vectors(self, subject, session, task, run, set_name: str = "sentences" ):
        """
        Load semantic vectors and keep only rows where NPZ['set'] == sentences,variety,occurrence.

        Returns:
            embeddings : (N, D)
            start_samp : (N,)
            end_samp   : (N,)
            sentences  : (N,)  # empty strings if NPZ has no 'sentences'
        """
        # set_name = (set_name or "sentences").strip().lower()

        # Load the combined NPZ (one file that contains multiple sets)
        et_probe = str(self.embedding_type).upper().replace("-", "_")
        preferred_variant = self.semantic_vectors_variant
        if preferred_variant is None and et_probe in {"GTR_T5", "GTRT5", "GT5", "GTR"}:
            preferred_variant = "with_gtr_t5"

        if preferred_variant:
            events_path = self._get_events_path(
                subject,
                session,
                task,
                run,
                "semantic_vectors",
                semantic_vectors_variant=preferred_variant,
            )
            if not os.path.exists(events_path):
                events_path = self._get_events_path(
                    subject,
                    session,
                    task,
                    run,
                    "semantic_vectors",
                )
        else:
            events_path = self._get_events_path(subject, session, task, run, "semantic_vectors")
        print("events_path", events_path)
        data = np.load(events_path, allow_pickle=True)

        # Pick embedding bank
        et = str(self.embedding_type).upper().replace("-", "_")
        if et == "SONAR":
            emb_keys = ["embeddings"]
        elif et in {"E5", "E_5"}:
            emb_keys = ["e5_embeddings"]
        elif et == "ADA":
            emb_keys = ["embeddings_ada"]
        elif et in {"GTR_T5", "GTRT5", "GT5", "GTR"}:
            emb_keys = ["embeddings_gtr_t5_base", "gtr_t5_embeddings", "gtr_t5", "gtr_embeddings"]
        else:
            raise ValueError(
                f"Unknown embedding_type {self.embedding_type!r}; expected 'SONAR', 'E5', 'ADA', or 'GTR_T5'."
            )

        embeddings = None
        for key in emb_keys:
            if key in data:
                embeddings = data[key]
                break
        if embeddings is None:
            raise KeyError(
                f"None of the embedding keys {emb_keys} found in {events_path}. Available keys: {list(data.keys())}"
            )

        # Required arrays
        start_times = data["start_times"]
        end_times = data["end_times"]

        # Optional payload
        lexical_element = data["lexical_element"] if "lexical_element" in data else None

        # --- Filter by 'set' ----------------------------------------------------
        if "set" not in data:
            raise KeyError(f"'set' key not found in {events_path}. Available keys: {list(data.keys())}")

        sets_raw = data["set"]  # could be object/bytes/str
        # Normalize to lowercase str
        sets_norm = np.array([str(s, "utf-8") if isinstance(s, (bytes, bytearray)) else str(s)
                              for s in sets_raw], dtype=object)
        sets_norm = np.char.lower(sets_norm.astype(str))

        if isinstance(set_name, (list, tuple, set)):
            mask = np.isin(sets_norm, [str(s).lower() for s in set_name])
        else:
            mask = (sets_norm == set_name)
        n_keep = int(mask.sum())
        if n_keep == 0:
            raise ValueError(f"No rows match set == {set_name!r} in {events_path}.")

        # Apply mask
        embeddings = embeddings[mask]
        start_times = start_times[mask]
        end_times = end_times[mask]
        if lexical_element is not None:
            lexical_element = lexical_element[mask]
        else:
            lexical_element = np.array([""] * n_keep, dtype=object)

        # Seconds → samples (ints). Lock end to onset + 3.0s
        start_samp = np.rint(start_times * self.sfreq).astype(int)
        # Check whether or not segment length was defined, if not, probably sentences - just use the duration (but don't forget to collate!)
        if self.segment_ms is  None:
            # Original behavior: use provided end_times
            end_samp = np.rint(end_times * self.sfreq).astype(int)
        else:
            # Fixed-length window from onset
            end_samp = start_samp + self._fixed_win_len

        return embeddings, start_samp, end_samp, lexical_element

    def _collect_semantic_vectors(self, subject, session, task, run, semantic_vectors, start_times, end_times):
        for semantic_vector, start_time, end_time in semantic_vectors, start_times, end_times:
            self.samples.append((subject, session, task, run, start_time, end_time, semantic_vector))

    def __getitem__(self, idx):
        # returns channels x time
        if idx >= len(self.samples):
            raise IndexError(
                f"Index {idx} is out of bounds for dataset of size {len(self.samples)}"
            )
        sample = self.samples[idx]
        subject, session, task, run, onset, offset, label, sentence = sample
        if self.include_info:
            info = {
                "dataset": "libribrain2025",
                "subject": subject,
                "session": session,
                "task": task,
                "run": run,
                "onset": torch.tensor(onset, dtype=torch.float32),
                "sentence": sentence,
                "segment_length": offset - onset
            }

        if (subject, session, task, run) not in self.open_h5_datasets:
            h5_path = self._ids_to_h5_path(subject, session, task, run)
            h5_dataset = h5py.File(h5_path, "r")["data"]
            self.open_h5_datasets[(subject, session, task, run)] = h5_dataset
        else:
            h5_dataset = self.open_h5_datasets[(subject, session, task, run)]

        if self.segment_ms is None:
            # Original variable window (respects tmin and stored offset)
            start = int(onset + self.tmin)
            end = int(offset)
        else:
            # Fixed window aligned to onset
            start = int(onset)
            end = start + self._fixed_win_len

        # Clamp to available recording length
        T = h5_dataset.shape[1]
        if start < 0:
            start = 0
        if end > T:
            end = T
        if end <= start:
            end = min(T, start + 1)
        data = h5_dataset[:, start:end]

        if end < start:
            print(f"Warning: end {end} is less than start {start}" )
            print("Sample information: ", idx, subject, session, task, run, onset, offset, label)
        if self.standardize:
            # data = (data - self.broadcasted_means) / self.broadcasted_stds
            broadcasted_stds = np.tile(
                self.channel_stds, (end - start, 1)).T
            broadcasted_means = np.tile(
                self.channel_means, (end - start, 1)).T
            data = (data - broadcasted_means) / broadcasted_stds

        if self.clipping_boundary is not None:
            data = self._clip_sample(data, self.clipping_boundary)

        if self.include_info:
            return [torch.tensor(data, dtype=torch.float32), label, info]
        return [torch.tensor(data, dtype=torch.float32), label]


if __name__ == "__main__":
    import time

    start_time = time.time()
    dataset = LibriBrainSemanticVectors(
        data_path="../../../../LibriBrain/serialized",
        preprocessing_str="bads+headpos+sss+notch+bp+ds",
        include_run_keys=[['0', '1', 'Sherlock1', '1']],
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=100, shuffle=True)
    batch = next(iter(loader))
    label_counts = torch.zeros(2)
    start_time = time.time()
    for i in range(len(dataset)):
        _, label = dataset[i]
        label_counts[label] += 1
        if i % 1000 == 0:
            print(time.time() - start_time)
            start_time = time.time()
    print(label_counts)
