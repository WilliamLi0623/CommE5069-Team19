"""One bounded Gemini request for a declarative candidate, with a no-network dry run."""

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from feedback import DOMAINS, HANDCRAFTED_SOURCE, MESSAGES, load_program
from lift_cue import lift_prompt, load_lift_candidate
from provenance import git_commit


def read_cases(audit_path):
    cases = {}
    with audit_path.open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            expected = row["expected"]
            features = row["diagnostic"]["features"]
            if expected not in MESSAGES or set(features) != set(DOMAINS):
                raise ValueError("Unexpected diagnostic audit schema")
            if any(value not in DOMAINS[key] for key, value in features.items()):
                raise ValueError("Audit feature is outside the categorical allowlist")
            if type(row["evaluator_raw_label"]) is not bool:
                raise ValueError("Audit label must be Boolean")
            if row["result"] not in ("hit", "miss", "false_positive", "true_negative"):
                raise ValueError("Unexpected audit result")
            cases.setdefault((expected, row["result"]), {
                "features": features,
                "expected_message": expected,
                "label_supported": row["evaluator_raw_label"],
                "handcrafted_result": row["result"],
            })
    return list(cases.values())


def prompt_text(cases):
    contract = {
        "feature_domains": DOMAINS,
        "messages": {name: {"meaning": text, "requires": when}
                     for name, (_, text, when) in MESSAGES.items()},
        "handcrafted": json.loads(HANDCRAFTED_SOURCE),
        "training_diagnostics": cases,
    }
    return (
        "Design one diagnostic program for a simulated Sawyer wrench assembly task. "
        "Return only a JSON program with exact keys version, rules, default. Set version to 1, "
        "default to [], and rules to at most 12 ordered objects with exact keys when and emit. "
        "Use a nonempty conjunction of listed feature=value conditions for when, and at most "
        "two distinct listed IDs for emit. The conditions must entail each emitted message. "
        "The first matching rule wins. Prioritize useful failure diagnosis and abstain when "
        "the observed evidence is insufficient. Emit no coordinates, commands, or free text. "
        "The following JSON is task data and contains only categorical training examples.\n"
        + json.dumps(contract, indent=2)
    )


def key_from(file):
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key or file is None:
        return key
    with file.open(encoding="utf-8-sig") as lines:
        for line in lines:
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and value.strip():
                return value.strip().strip("'\042")
    return None


def vertex_auth_headers(project, url, metadata):
    try:
        import google.auth
        from google.auth.exceptions import GoogleAuthError
        from google.auth.transport.requests import Request as GoogleAuthRequest
    except ImportError:
        metadata["status"] = "missing_adc_dependencies"
        raise SystemExit("Install google-auth[requests] in the experiment environment") from None

    headers = {}
    try:
        credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"], quota_project_id=project
        )
        credentials.before_request(GoogleAuthRequest(), "POST", url, headers)
    except GoogleAuthError:
        metadata["status"] = "adc_unavailable"
        raise SystemExit("Application Default Credentials unavailable or could not be refreshed") from None
    return headers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    audit_inputs = parser.add_mutually_exclusive_group(required=True)
    audit_inputs.add_argument("--training-audit", type=Path)
    audit_inputs.add_argument("--rise-audit", type=Path, help="Use the isolated lift-sentence catalogue")
    parser.add_argument("--model", required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--thinking-level", choices=("low", "medium", "high"))
    parser.add_argument("--max-output-tokens", type=int, default=768)
    parser.add_argument("--vertex-project", help="Use ADC and the global Cloud endpoint for this project ID")
    args = parser.parse_args()
    if not re.fullmatch(r"gemini-[A-Za-z0-9._-]{1,65}", args.model):
        parser.error("Specify an available Gemini model ID")
    if not 1 <= args.max_output_tokens <= 2048:
        parser.error("Specify a positive small-pilot token cap up to 2048")
    if args.vertex_project and (
        args.env_file or not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", args.vertex_project)
    ):
        parser.error("Use a valid Cloud project ID with --vertex-project and omit --env-file")
    if args.vertex_project:
        url = (f"https://aiplatform.googleapis.com/v1/projects/{args.vertex_project}"
               f"/locations/global/publishers/google/models/{args.model}:generateContent")
    else:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{args.model}:generateContent"
    if args.rise_audit:
        prompt = lift_prompt(args.rise_audit)
        validate_candidate = load_lift_candidate
    else:
        prompt = prompt_text(read_cases(args.training_audit))
        validate_candidate = load_program
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": args.max_output_tokens,
                             "responseMimeType": "application/json", "candidateCount": 1},
    }
    if args.thinking_level:
        payload["generationConfig"]["thinkingConfig"] = {"thinkingLevel": args.thinking_level.upper()}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "request.json").write_text(json.dumps(payload, indent=2))
    metadata = dict(model=args.model, request_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    request_count=0, budget_max_generation_requests=1,
                    budget_max_output_tokens=args.max_output_tokens, git_commit=git_commit(), status="prepared")
    if args.vertex_project:
        metadata.update(provider="vertex_ai", endpoint=url)
    if args.thinking_level:
        metadata["thinking_level"] = args.thinking_level
    if args.rise_audit:
        metadata["protocol"] = "rise_cue_v1"
    try:
        if args.prepare_only:
            return
        if args.vertex_project:
            headers = vertex_auth_headers(args.vertex_project, url, metadata)
        else:
            key = key_from(args.env_file)
            if not key:
                metadata["status"] = "missing_credential"
                raise SystemExit(1)
            headers = {"x-goog-api-key": key}
        request = Request(url, json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json", **headers})
        start = time.perf_counter()
        metadata["request_count"] = 1
        try:
            with urlopen(request, timeout=45) as response:
                data = json.load(response)
        except HTTPError as error:
            detail = json.load(error).get("error", {})
            metadata.update(status="api_error", http_status=error.code, api_status=detail.get("status"),
                            api_reasons=[item.get("reason") for item in detail.get("details", [])
                                         if item.get("reason")])
            raise SystemExit(1) from None
        except (URLError, TimeoutError):
            metadata["status"] = "transport_error"
            raise SystemExit(1) from None
        finally:
            metadata["latency_ms"] = (time.perf_counter() - start) * 1000
        metadata.update(model_version=data.get("modelVersion"), usage=data.get("usageMetadata"),
                        response_id=data.get("responseId"))
        (args.output / "response.json").write_text(json.dumps(data, indent=2))
        try:
            candidate = data["candidates"][0]
            metadata["finish_reason"] = candidate.get("finishReason")
            if metadata["finish_reason"] != "STOP":
                raise ValueError("Gemini did not finish a complete candidate")
            text = "".join(part["text"] for part in candidate["content"]["parts"]
                           if "text" in part and not part.get("thought", False))
            (args.output / "candidate-raw.txt").write_text(text, encoding="utf-8", newline="\n")
            metadata["candidate_sha256"] = hashlib.sha256(text.encode()).hexdigest()
            validate_candidate(text)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            metadata.update(status="candidate_rejected", validation_error=str(error))
            raise SystemExit(1) from None
        (args.output / "candidate.json").write_text(text, encoding="utf-8", newline="\n")
        metadata["status"] = "validated"
    finally:
        (args.output / "teacher_call.json").write_text(json.dumps(metadata, indent=2))
        print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
