"""
llm_tagger.py
-------------
Runs the SAME tagging prompt on GPT-4o-mini (cloud) and Llama 3 (local, Ollama)
so the two models are compared fairly.

Every provider below speaks the OpenAI-compatible chat API, so one script covers all.

Install:
    pip install openai

Providers and keys:
    gemini  -> free tier, no card (Google AI Studio key)   export GEMINI_API_KEY="..."
    openai  -> paid pay-as-you-go              export OPENAI_API_KEY="sk-..."
    vercel  -> Vercel AI Gateway               export AI_GATEWAY_API_KEY="..."
    ollama  -> local, no key (run: ollama pull llama3)

Usage:
    python llm_tagger.py --provider gemini --in forms_filled --out out_gemini --limit 1   # smoke test
    python llm_tagger.py --provider gemini --in forms_filled --out out_gemini
    python llm_tagger.py --provider ollama --in forms_filled --out out_llama3

Input  : the FILLED synthetic forms (.txt)  -> your original files, not the tagged ones.
Output : one tagged .txt per form, same filename. Already-finished files are skipped,
         so you can stop and resume safely (useful with daily rate limits).
"""

import os
import sys
import time
import argparse
from pathlib import Path

from openai import OpenAI, RateLimitError, APIError

PROVIDERS = {
    # base_url, env var holding the key, default model id
    # Free tier, no card: get a key in Google AI Studio (https://aistudio.google.com)
    "gemini": dict(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                   key_env="GEMINI_API_KEY", model="gemini-3.5-flash-lite",
                   extra={"reasoning_effort": "low"}),
    "openai": dict(base_url=None, key_env="OPENAI_API_KEY", model="gpt-4o-mini"),
    "vercel": dict(base_url="https://ai-gateway.vercel.sh/v1", key_env="AI_GATEWAY_API_KEY",
                   model="openai/gpt-4o-mini"),
    "ollama": dict(base_url="http://localhost:11434/v1", key_env=None, model="llama3"),
}

SYSTEM_PROMPT = """You anonymise administrative forms written in Arabic, French, or both.
You receive the text of a FILLED form. Replace every personal value with a tag of the form
[user_<field>], where <field> is a short French snake_case name for the field.

Personal values to replace: names, dates tied to the person (birth, accident, work, signature),
places, addresses, ID / registration / account numbers, phone numbers, emails, employer details,
professions, and medical details written in free text.

Examples of tags: [user_nom], [user_prenom], [user_date_naissance], [user_lieu_naissance],
[user_adresse], [user_telephone], [user_email], [user_num_immatriculation], [user_profession].

Rules:
1. Keep every label and all other text exactly as it is, including line breaks and page markers.
2. Never output an original personal value.
3. The same field always gets the same tag, even if its value appears in both Arabic and French.
4. For other people (doctor, employer, child, witness, third party) add the role to the tag,
   for example [user_nom_medecin], [user_adresse_employeur], [user_nom_complet_temoin_1].
5. Do not tag yes/no answers, ticked boxes, form codes, or printed template text.
6. Do not invent values, do not translate, and add no commentary or code fences.
Output ONLY the tagged form text.

Example input:
Nom : Kassimi
Prénoms : Zakaria
Né(e) le : 02/03/1985 à : Blida
الاسم : زكرياء
Example output:
Nom : [user_nom]
Prénoms : [user_prenom]
Né(e) le : [user_date_naissance] à : [user_lieu_naissance]
الاسم : [user_prenom]
"""


def make_client(provider: str) -> OpenAI:
    cfg = PROVIDERS[provider]
    key = "ollama"                       # Ollama ignores the key but the SDK needs one
    if cfg["key_env"]:
        key = os.environ.get(cfg["key_env"])
        if not key:
            sys.exit(f"Missing environment variable {cfg['key_env']} for provider '{provider}'.")
    kwargs = {"api_key": key, "timeout": 6000.0, "max_retries": 0}
    if cfg["base_url"]:
        kwargs["base_url"] = cfg["base_url"]
    if cfg.get("headers"):
        kwargs["default_headers"] = cfg["headers"]
    return OpenAI(**kwargs)


def tag_form(client: OpenAI, model: str, text: str, extra: dict = None, max_retries: int = 8) -> str:
    """Send one form to the model. Retries with backoff on rate limits."""
    for attempt in range(max_retries):
        try:
            print("   sent, waiting for the model (up to 90 s)...", flush=True)
            resp = client.chat.completions.create(
                model=model,
                temperature=0,           # deterministic, as required by the project spec
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                **(extra or {}),
            )
            if isinstance(resp, str):
                raise RuntimeError("Server did not return a completion. Raw reply: " + resp[:500])
            return resp.choices[0].message.content.strip()
        except RateLimitError:
            wait = 30 * (attempt + 1)
            print(f"   rate limited, waiting {wait}s (attempt {attempt + 1}/{max_retries})")
            time.sleep(wait)
        except APIError as e:
            wait = 30 * (attempt + 1)      # busy model (503) or network hiccup: back off
            print(f"   API error: {e}\n   retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
            time.sleep(wait)
        except RuntimeError:
            raise
    raise RuntimeError("Gave up after repeated errors / rate limits.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=PROVIDERS)
    ap.add_argument("--model", help="override the provider's default model id")
    ap.add_argument("--in", dest="inp", required=True, help="folder with filled .txt forms")
    ap.add_argument("--out", required=True, help="folder for tagged outputs")
    ap.add_argument("--limit", type=int, help="only process the first N files (smoke test)")
    ap.add_argument("--delay", type=float, default=5.0,
                    help="seconds between requests (free tiers allow about 15 per minute)")
    args = ap.parse_args()

    model = args.model or PROVIDERS[args.provider]["model"]
    client = make_client(args.provider)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(Path(args.inp).glob("*.txt"))
    if args.limit:
        files = files[: args.limit]
    print(f"Provider={args.provider}  model={model}  files={len(files)}")

    for i, f in enumerate(files, 1):
        target = out_dir / f.name
        if target.exists():
            print(f"[{i}/{len(files)}] {f.name}: already done, skipping")
            continue
        print(f"[{i}/{len(files)}] {f.name}")
        try:
            tagged = tag_form(client, model, f.read_text(encoding="utf-8"),
                              PROVIDERS[args.provider].get("extra"))
        except Exception as e:
            print(f"   FAILED: {e}")
            continue
        target.write_text(tagged, encoding="utf-8")
        if args.provider != "ollama":
            time.sleep(args.delay)

    print("Done.")


if __name__ == "__main__":
    main()