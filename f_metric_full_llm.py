import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI


SUPPORTED_MODES = {"few-shot", "explicit-cot"}
OPENAI_MODEL = "gpt-4o"
MODEL_NAMES = {
    "chatgpt-4o": "ChatGPT-4o",
    "gemma": "Gemma",
    "llama": "Llama",
    "qwen": "Qwen",
    "vietcuna": "Vietcuna",
}
MODEL_ORDER = ("chatgpt-4o", "gemma", "llama", "qwen", "vietcuna")
MODE_ORDER = ("few-shot", "explicit-cot")


def normalize_test_mode(mode: str) -> Optional[str]:
    normalized = re.sub(r"[\s_]+", "-", mode.strip().lower())
    if normalized in {"few-shot", "few-shot-cot"}:
        return "few-shot"
    if normalized == "explicit-cot":
        return "explicit-cot"
    return None


def identify_model(filename: str) -> Optional[Tuple[str, str]]:
    stem = Path(filename).stem.lower()
    for slug, display_name in MODEL_NAMES.items():
        if slug in stem:
            return slug, display_name
    return None


class OpenAIEngine:
    """
    Dùng chung OpenAI client cho cả Extractor và Verifier.
    """

    def __init__(self, model_name: str = OPENAI_MODEL):
        self.model_name = model_name
        env_path = Path(__file__).resolve().parents[3] / ".env"
        load_dotenv(dotenv_path=env_path)
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                f"OPENAI_API_KEY is missing. Add it to {env_path} "
                "or set it in the environment."
            )
        self.client = OpenAI(api_key=api_key)
        print(f"[Model] OpenAI client ready ({model_name}).", flush=True)

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 256,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=0,
        )
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise ValueError("OpenAI returned an empty response.")
        return content.strip()


class ClaimExtractor:
    def __init__(self, engine: OpenAIEngine):
        self.engine = engine

    def _build_messages(self, text: str) -> List[Dict[str, str]]:
        system = """
Bạn là chuyên gia tách atomic claim phục vụ fact-checking.

Nhiệm vụ: Tách đoạn văn thành các atomic claim. Trả lời hoàn toàn bằng tiếng Việt.

Quy tắc:
- Mỗi claim chỉ chứa MỘT khẳng định thực tế.
- Mỗi claim phải hiểu được độc lập.
- Tách các thông tin độc lập thành nhiều claim.
- Giữ nguyên tên riêng, ngày tháng, số liệu, địa điểm.
- Không suy diễn, không tóm tắt, không bỏ sót thông tin.
- Chỉ xuất claim, mỗi dòng một claim, không đánh số, không bullet.
""".strip()
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ]

    def extract(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []

        messages = self._build_messages(text)
        print("[Claims] Asking model to extract atomic claims...", flush=True)
        raw = self.engine.generate(messages, max_new_tokens=300)

        claims = []
        for line in re.split(r"[\n\r]+", raw):
            line = re.sub(r"^\s*[-*\d.\)]+\s*", "", line).strip()
            if line:
                claims.append(line)
        print(f"[Claims] Extracted {len(claims)} claims.", flush=True)
        return claims


class ClaimVerifier:
    def __init__(self, engine: OpenAIEngine):
        self.engine = engine

    def _build_messages(self, claim: str, evidence: str) -> List[Dict[str, str]]:
        system = """
Bạn là chuyên gia kiểm chứng claim dựa trên bằng chứng được cung cấp.

Nhiệm vụ: Xác định xem BẰNG CHỨNG THAM CHIẾU có hỗ trợ đầy đủ KHẲNG ĐỊNH hay không.

- Chỉ dùng thông tin trong BẰNG CHỨNG THAM CHIẾU, không dùng kiến thức bên ngoài.
- Trả lời YES chỉ khi mọi thông tin quan trọng trong KHẲNG ĐỊNH đều được bằng chứng hỗ trợ.
- Trả lời NO nếu bằng chứng thiếu, mâu thuẫn, chỉ hỗ trợ một phần, hoặc không liên quan.

Chỉ được xuất đúng một từ: YES hoặc NO.
""".strip()

        user = f"""KHẲNG ĐỊNH:
{claim}

BẰNG CHỨNG THAM CHIẾU:
{evidence}
"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def verify(self, claim: str, evidence: str) -> Dict:
        if not claim or not evidence:
            return {"raw": "NO", "score": 0.0}

        messages = self._build_messages(claim, evidence)
        print("[Verify] Checking claim against reference answer...", flush=True)
        raw = self.engine.generate(messages, max_new_tokens=5).strip().upper()

        if re.fullmatch(r"YES[.!]?", raw):
            print("[Verify] Result: supported (YES).", flush=True)
            return {"raw": "YES", "score": 1.0}
        if re.fullmatch(r"NO[.!]?", raw):
            print("[Verify] Result: not supported (NO).", flush=True)
            return {"raw": "NO", "score": 0.0}
        raise ValueError(f"Verifier returned an invalid label: {raw!r}")


class FactualityMetric:
    def __init__(self):
        self.engine = OpenAIEngine()
        self.extractor = ClaimExtractor(self.engine)
        self.verifier = ClaimVerifier(self.engine)

    def full_item_report(self, item: Dict) -> Dict:
        evidence = (
            item.get("expected_answer")
            or item.get("reference_answer")
            or item.get("ground_truth")
            or item.get("target_answer")
            or item.get("answer_key")
            or ""
        )
        if not isinstance(evidence, str) or not evidence.strip():
            question_id = item.get("question_id") or item.get("id", "unknown")
            raise ValueError(
                f"Question {question_id} has no reference answer to use as evidence."
            )
        answer = (
            item.get("final_answer")
            or item.get("answer")
            or item.get("model_response")
            or ""
        )

        print("[Question] Extracting claims from model answer...", flush=True)
        claims = self.extractor.extract(answer)

        results = []
        for i, claim in enumerate(claims, 1):
            print(f"[Question] Verifying claim {i}/{len(claims)}...", flush=True)
            res = self.verifier.verify(claim, evidence)
            results.append({
                "claim": claim,
                "raw": res["raw"],
                "supported": res["score"] == 1.0,
            })

        supported_count = sum(r["supported"] for r in results)
        escr = (
            supported_count / len(results)
            if results else None
        )

        return {
            "evidence": evidence,
            "answer": answer,
            "claims": results,
            "escr": escr,
            "supported_claims": supported_count,
            "num_claims": len(results),
        }


def select_inputs(input_dir: Path) -> Dict[Tuple[str, str], List[Path]]:
    selected: Dict[Tuple[str, str], List[Path]] = {}
    for json_path in sorted(input_dir.glob("*.json")):
        model = identify_model(json_path.name)
        if model is None:
            continue

        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        metadata = data.get("metadata", {})
        mode_value = metadata.get("test_mode", "") if isinstance(metadata, dict) else ""
        mode = normalize_test_mode(str(mode_value))
        if mode not in SUPPORTED_MODES:
            continue

        key = (model[0], mode)
        selected.setdefault(key, []).append(json_path)

    return selected


def write_json_atomic(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    temporary_path.replace(path)


def build_escr_result(
    reports: List[Dict],
    model_name: str,
    mode: str,
    json_paths: List[Path],
    total_questions: int,
    completed: bool,
    checkpoint: Optional[int],
) -> Dict:
    total_claims = sum(report["num_claims"] for report in reports)
    total_supported = sum(report["supported_claims"] for report in reports)
    question_escrs = [
        report["escr"] for report in reports if report["escr"] is not None
    ]
    return {
        "metadata": {
            "metric": "Evidence-Supported Claim Rate (ESCR)",
            "evidence_basis": "expected_answer",
            "model": model_name,
            "mode": mode,
            "input_files": [json_path.name for json_path in json_paths],
            "num_questions": len(reports),
            "total_questions": total_questions,
            "completed": completed,
            "checkpoint": checkpoint,
            "total_checkpoints": 5,
        },
        "summary": {
            "total_claims": total_claims,
            "supported_claims": total_supported,
            "overall_escr": total_supported / total_claims if total_claims else None,
            "mean_question_escr": (
                sum(question_escrs) / len(question_escrs)
                if question_escrs else None
            ),
            "questions_with_claims": len(question_escrs),
        },
        "results": reports,
    }


def run_model_mode(
    json_paths: List[Path],
    model: FactualityMetric,
    model_name: str,
    mode: str,
    output_dir: Path,
    checkpoint_number: int,
    sample_size: Optional[int] = None,
) -> Dict:
    items = []
    input_fingerprint = []
    for json_path in json_paths:
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        file_items = data.get("results", [])
        if sample_size is not None:
            file_items = file_items[:sample_size]
        stat = json_path.stat()
        input_fingerprint.append({
            "name": json_path.name,
            "size": stat.st_size,
            "modified_ns": stat.st_mtime_ns,
            "items": len(file_items),
        })
        items.extend((json_path, idx, item) for idx, item in enumerate(file_items))

    total_questions = len(items)
    if not total_questions:
        raise ValueError(f"No questions found for {model_name}/{mode}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_path = checkpoint_dir / (
        f"escr_{model_name.lower().replace('-', '_')}_{mode}.checkpoint.json"
    )
    output_path = output_dir / f"escr_{model_name.lower().replace('-', '_')}_{mode}.json"
    checkpoint_data: Dict[str, Any] = {
        "input_fingerprint": input_fingerprint,
        "sample_size": sample_size,
        "next_index": 0,
        "reports": [],
    }

    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            checkpoint_data = json.load(f)
        if (
            checkpoint_data.get("input_fingerprint") != input_fingerprint
            or checkpoint_data.get("sample_size") != sample_size
        ):
            raise ValueError(
                f"Checkpoint inputs changed for {model_name}/{mode}. "
                f"Move or remove {checkpoint_path} before starting a new run."
            )

    reports = checkpoint_data.get("reports", [])
    next_index = checkpoint_data.get("next_index", 0)
    if next_index != len(reports) or next_index > total_questions:
        raise ValueError(f"Invalid checkpoint state in {checkpoint_path}.")

    print(
        f"\n===== MODEL CHECKPOINT {checkpoint_number}/5: {model_name} / {mode} "
        f"({next_index}/{total_questions} questions already saved) =====",
        flush=True,
    )
    for item_index in range(next_index, total_questions):
        json_path, source_index, item = items[item_index]
        question_id = (
            item.get("question_id")
            or item.get("id")
            or f"Q{source_index + 1:06d}"
        )
        print(
            f"\n===== {model_name} / {mode}: "
            f"{item_index + 1}/{total_questions} ({question_id}) =====",
            flush=True,
        )
        report = model.full_item_report(item)
        report["question_id"] = question_id
        report["question"] = item.get("question") or item.get("question_text") or ""
        report["source_file"] = json_path.name
        reports.append(report)

        next_index = item_index + 1
        checkpoint_data["next_index"] = next_index
        checkpoint_data["reports"] = reports
        write_json_atomic(checkpoint_path, checkpoint_data)
    result = build_escr_result(
        reports=reports,
        model_name=model_name,
        mode=mode,
        json_paths=json_paths,
        total_questions=total_questions,
        completed=next_index == total_questions,
        checkpoint=checkpoint_number,
    )
    write_json_atomic(output_path, result)
    print(
        f"Checkpoint {checkpoint_number}/5 saved: {model_name} / {mode} "
        f"({next_index}/{total_questions} questions) → {output_path}",
        flush=True,
    )
    return result


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    experiments_dir = script_dir.parents[1]
    parser = argparse.ArgumentParser(
        description="Calculate Evidence-Supported Claim Rate for few-shot and explicit CoT results."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=experiments_dir / "results",
        help="Directory containing model answer JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "result",
        help="Directory where per-model, per-mode ESCR JSON files are saved.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional maximum questions per input file; defaults to all questions.",
    )
    parser.add_argument(
        "--checkpoint",
        type=int,
        choices=range(1, 6),
        help=(
            "Run one model checkpoint: 1=ChatGPT-4o, 2=Gemma, 3=Llama, "
            "4=Qwen, 5=Vietcuna. Each checkpoint processes all questions in "
            "both modes. Progress resumes automatically if rerun."
        ),
    )
    args = parser.parse_args()

    selected_inputs = select_inputs(args.input_dir)
    if not selected_inputs:
        raise FileNotFoundError(
            f"No few-shot or explicit-cot result JSON files found in {args.input_dir}"
        )

    selected_models = (
        [MODEL_ORDER[args.checkpoint - 1]]
        if args.checkpoint is not None
        else list(MODEL_ORDER)
    )
    selected_groups = [
        (model_slug, mode, selected_inputs[(model_slug, mode)])
        for model_slug in selected_models
        for mode in MODE_ORDER
        if (model_slug, mode) in selected_inputs
    ]
    missing_groups = [
        f"{MODEL_NAMES[model_slug]} / {mode}"
        for model_slug in selected_models
        for mode in MODE_ORDER
        if (model_slug, mode) not in selected_inputs
    ]
    if missing_groups:
        raise FileNotFoundError(
            "Missing required input groups: " + ", ".join(missing_groups)
        )

    print(
        f"[Run] Checkpoint plan: {len(selected_models)} model(s), "
        f"{len(selected_groups)} model/mode groups.",
        flush=True,
    )
    for model_slug, mode, paths in selected_groups:
        print(
            f"[Run] Checkpoint {MODEL_ORDER.index(model_slug) + 1}/5 — "
            f"{MODEL_NAMES[model_slug]} / {mode}: "
            f"{len(paths)} input file(s): {', '.join(path.name for path in paths)}",
            flush=True,
        )
    print("[Run] Initializing the OpenAI claim extractor/verifier...", flush=True)
    metric = FactualityMetric()
    print("[Run] OpenAI initialization completed; starting selected checkpoint(s).", flush=True)
    for model_slug, mode, input_paths in selected_groups:
        checkpoint_number = MODEL_ORDER.index(model_slug) + 1
        run_model_mode(
            json_paths=input_paths,
            model=metric,
            model_name=MODEL_NAMES[model_slug],
            mode=mode,
            output_dir=args.output_dir,
            checkpoint_number=checkpoint_number,
            sample_size=args.sample_size,
        )