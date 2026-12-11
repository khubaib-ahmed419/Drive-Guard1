import json
from pathlib import Path
from collections import defaultdict
import yaml

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


class FacialDatasetLoader:
    """
    Indexes raw videos and frame sequences across UTA-RLDD, NTHU-DDD, and DMD
    into a unified manifest for feature extraction.

    Unified Class Mapping (matches config/facial.yaml):
        0: Alert
        1: Fatigued
        2: Drowsy
        3: Distracted
    """

    def __init__(self, config_path: str = "config/facial.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.raw_dir = Path(cfg["training"]["raw_data_dir"])
        self.class_names = {int(k): v for k, v in cfg["classes"].items()}

    def _load_uta_rldd(self) -> list[dict]:
        """
        Parses UTA-RLDD structure:
            UTA-RLDD/FoldX_partY/<subject_id>/<label>[_part].<ext>
        Maps: 0 -> Alert (0), 5 -> Fatigued (1), 10 -> Drowsy (2).
        """
        uta_dir = self.raw_dir / "UTA-RLDD"
        if not uta_dir.exists():
            return []

        label_map = {"0": 0, "5": 1, "10": 2}
        samples = []

        for file_path in sorted(uta_dir.rglob("*")):
            if file_path.suffix.lower() not in VIDEO_EXTS:
                continue
            try:
                if not file_path.is_file():
                    continue
            except OSError:
                continue

            stem = file_path.stem
            prefix = stem.split("_")[0]
            if prefix not in label_map:
                continue

            subject_id = f"uta_{file_path.parent.name}"
            fold_folder = file_path.parent.parent.name.lower()
            split = "val" if fold_folder.startswith("fold5") else "train"

            samples.append(
                {
                    "dataset": "UTA-RLDD",
                    "source_type": "video",
                    "paths": [str(file_path)],
                    "label": label_map[prefix],
                    "class_name": self.class_names[label_map[prefix]],
                    "subject_id": subject_id,
                    "clip_id": f"{subject_id}_{stem}",
                    "split": split,
                }
            )
        return samples

    def _load_nthu_ddd(self) -> list[dict]:
        """
        Parses NTHU-DDD frame structure:
            NTHU-DDD/Multi class/train/notdrowsy/<subj>_<glasses>_<scenario>_<frame>_notdrowsy.jpg
            NTHU-DDD/Multi class/train/drowsy/<subcat>/<subj>_<glasses>_<scenario>_<frame>_drowsy.jpg
        """
        nthu_dir = self.raw_dir / "NTHU-DDD"
        if not nthu_dir.exists():
            return []

        # Support both direct NTHU-DDD/<label> and NTHU-DDD/Multi class/train/<label>
        base_dir = nthu_dir / "Multi class" / "train"
        if not base_dir.exists():
            base_dir = nthu_dir

        folder_label_map = {"notdrowsy": 0, "drowsy": 2}
        grouped_frames = defaultdict(list)

        for label_folder_name, label_id in folder_label_map.items():
            sub_dir = base_dir / label_folder_name
            if not sub_dir.exists():
                continue

            # Recursive rglob so drowsy/{sleepyCombination,slowBlinkWithNodding,yawning} are all found
            for img_path in sub_dir.rglob("*"):
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                    continue

                parts = img_path.stem.split("_")
                if len(parts) >= 5:
                    subject = parts[0]
                    scenario_key = "_".join(parts[:3])
                    try:
                        frame_num = int(parts[3])
                    except ValueError:
                        frame_num = 0
                else:
                    subject = "unknown"
                    scenario_key = img_path.stem
                    frame_num = 0

                group_key = (label_id, subject, scenario_key)
                grouped_frames[group_key].append((frame_num, str(img_path)))

        samples = []
        all_subjects = sorted({k[1] for k in grouped_frames.keys()})
        val_subjects = set(all_subjects[-max(1, len(all_subjects) // 5) :]) if all_subjects else set()

        for (label_id, subject, scenario_key), frame_list in sorted(grouped_frames.items()):
            frame_list.sort(key=lambda x: x[0])
            ordered_paths = [p for _, p in frame_list]
            split = "val" if subject in val_subjects else "train"

            samples.append(
                {
                    "dataset": "NTHU-DDD",
                    "source_type": "image_sequence",
                    "paths": ordered_paths,
                    "label": label_id,
                    "class_name": self.class_names[label_id],
                    "subject_id": f"nthu_{subject}",
                    "clip_id": f"nthu_{scenario_key}_{label_id}",
                    "split": split,
                }
            )
        return samples

    def _load_dmd(self, min_segment_frames: int = 30) -> list[dict]:
        """
        Parses Driver Monitoring Dataset (DMD) OpenLABEL annotations:
            DMD/dmd/<group>/<subj>/<session>/*_rgb_face.mp4
            DMD/dmd/<group>/<subj>/<session>/*_rgb_ann_distraction.json
        Maps:
            driver_actions/safe_drive & gaze_on_road/looking_road -> 0 (Alert)
            gaze_on_road/not_looking_road & driver_actions/{radio,drinking,reach_side,
            talking_to_passenger,texting,calling,hair_and_makeup,standstill_or_wear_glasses} -> 3 (Distracted)
        Holds out group 'gZ' (subjects 33, 36, 37) for validation ('val').
        """
        dmd_dir = self.raw_dir / "DMD"
        if not dmd_dir.exists():
            return []

        distracted_actions = {
            "gaze_on_road/not_looking_road",
            "driver_actions/radio",
            "driver_actions/drinking",
            "driver_actions/reach_side",
            "driver_actions/talking_to_passenger",
            "driver_actions/texting",
            "driver_actions/calling",
            "driver_actions/hair_and_makeup",
            "driver_actions/standstill_or_wear_glasses",
        }
        alert_actions = {
            "driver_actions/safe_drive",
        }

        samples = []
        for json_path in sorted(dmd_dir.rglob("*_rgb_ann_distraction.json")):
            session_dir = json_path.parent
            face_videos = sorted(session_dir.glob("*_rgb_face.mp4"))
            if not face_videos:
                continue
            face_video = face_videos[0]

            # Path layout: .../dmd/<group>/<subj_num>/<session>/file.json
            session_name = session_dir.name
            subj_num = session_dir.parent.name
            group_name = session_dir.parent.parent.name
            subject_id = f"dmd_{group_name}_{subj_num}"
            split = "val" if group_name == "gZ" else "train"

            with open(json_path, "r", encoding="utf-8") as f:
                ann = json.load(f)

            openlabel = ann.get("openlabel", ann)
            frame_shift = (
                openlabel.get("streams", {})
                .get("face_camera", {})
                .get("stream_properties", {})
                .get("sync", {})
                .get("frame_shift", 0)
            )

            actions = openlabel.get("actions", {})
            raw_intervals = []
            for act_obj in actions.values():
                act_type = act_obj.get("type", "")
                if act_type in distracted_actions:
                    label_id = 3
                elif act_type in alert_actions:
                    label_id = 0
                else:
                    continue

                for iv in act_obj.get("frame_intervals", []):
                    start = max(0, int(iv["frame_start"]) - int(frame_shift))
                    end = max(start, int(iv["frame_end"]) - int(frame_shift))
                    if (end - start + 1) >= min_segment_frames:
                        raw_intervals.append((start, end, label_id))

            # Merge overlapping intervals of the same label so we don't duplicate frames
            raw_intervals.sort(key=lambda x: (x[2], x[0], x[1]))
            merged_segments = []
            for start, end, label_id in raw_intervals:
                if merged_segments and merged_segments[-1]["label"] == label_id and start <= merged_segments[-1]["end"] + 5:
                    merged_segments[-1]["end"] = max(merged_segments[-1]["end"], end)
                else:
                    merged_segments.append({"start": start, "end": end, "label": label_id})

            if not merged_segments:
                continue

            samples.append(
                {
                    "dataset": "DMD",
                    "source_type": "video_segments",
                    "paths": [str(face_video)],
                    "segments": merged_segments,
                    "subject_id": subject_id,
                    "clip_id": f"{subject_id}_{session_name}",
                    "split": split,
                }
            )
        return samples

    def load_all(self) -> list[dict]:
        samples = []
        samples.extend(self._load_uta_rldd())
        samples.extend(self._load_nthu_ddd())
        samples.extend(self._load_dmd())
        return samples

    def summary(self, samples: list[dict]) -> None:
        print(f"\nTotal indexed video/sequence items: {len(samples)}")
        by_dataset = defaultdict(int)
        by_class = defaultdict(int)
        by_split = defaultdict(int)

        for s in samples:
            if s["source_type"] == "video_segments":
                for seg in s["segments"]:
                    by_dataset[s["dataset"]] += 1
                    by_class[f"{seg['label']} ({self.class_names[seg['label']]})"] += 1
                    by_split[s["split"]] += 1
            else:
                by_dataset[s["dataset"]] += 1
                by_class[f"{s['label']} ({s['class_name']})"] += 1
                by_split[s["split"]] += 1

        print("By Dataset (clips/segments):", dict(by_dataset))
        print("By Class   (clips/segments):", dict(by_class))
        print("By Split   (clips/segments):", dict(by_split))


if __name__ == "__main__":
    loader = FacialDatasetLoader()
    all_samples = loader.load_all()
    loader.summary(all_samples)