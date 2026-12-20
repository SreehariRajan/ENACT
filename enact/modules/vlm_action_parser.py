#!/usr/bin/env python3
"""
VLM Action Parser: image + high-level text → structured keyframe sequence

Single VLM call. No intermediate action list. No two-stage expansion.

Given a scene image and a short description like "walk to the chair and sit",
the VLM directly produces an ordered list of N keyframes covering:
  - approach poses  (contact_type="floor")  feet on floor, person walking in
  - interaction pose (contact_type="object") body-part contacting target object

Each keyframe also carries a flux_prompt — a Flux.1-Kontext edit instruction
the VLM writes inline, so no separate prompt-generation pass is needed.

Supported providers
-------------------
  local      Qwen3-VL-8B-Instruct  (default)
  anthropic  claude-sonnet-4-5-20250929
  openai     gpt-4o
"""

import os
import json
from typing import List, Optional
from dataclasses import dataclass, field


FACING_TO_ANGLE = {
    "forward": 180.0,
    "forward_left": 210.0,
    "forward_right": 150.0,
    "left": 270.0,
    "right": 90.0,
    "backward": 0.0,
}

# ── Data class ────────────────────────────────────────────────────────────────

@dataclass
class Keyframe:
    """A single pose keyframe in the interaction plan."""

    keyframe_id:       int
    description:       str          # e.g. "human walking toward the chair"
    contact_type:      str          # "floor" | "object"

    verb:              str          # walk, step, sit, lean, grab, …
    body_part:         str          # L_Leg / R_Leg / feet / gluteus / back / R_Hand / …
    target_object:     str          # floor | chair | cup | …
    target_part:       Optional[str]  # seat | backrest | handle | None
    orientation_angle: float        # human yaw relative to the viewpoint, 0–360°

    flux_prompt: str = field(default="")  # Flux.1-Kontext edit prompt (VLM-written)
    kimodo_walk_prompt:        str = field(default="")  # Kimodo walk phase prompt
    kimodo_interaction_prompt: str = field(default="")  # Kimodo interaction phase prompt
    feet_on_ground: bool = field(default=True)  # True if both feet contact the floor
                                                 # at the interaction pose (e.g. standing,
                                                 # walking). False for sitting, kneeling
                                                 # with raised feet, reaching overhead, etc.

    def __repr__(self):
        tag = f"[{self.contact_type:>6}]"
        tp  = f".{self.target_part}" if self.target_part else ""
        return (f"KF{self.keyframe_id:02d} {tag}  {self.verb:<8}  "
                f"{self.body_part:>8} → {self.target_object + tp:<20}  "
                f"{self.orientation_angle:>5.0f}°  {self.description}")

    def to_dict(self) -> dict:
        return {
            "keyframe_id":       self.keyframe_id,
            "description":       self.description,
            "contact_type":      self.contact_type,
            "verb":              self.verb,
            "body_part":         self.body_part,
            "target_object":     self.target_object,
            "target_part":       self.target_part or "",
            "orientation_angle": self.orientation_angle,
            "flux_prompt":                self.flux_prompt,
            "kimodo_walk_prompt":         self.kimodo_walk_prompt,
            "kimodo_interaction_prompt":  self.kimodo_interaction_prompt,
            "feet_on_ground":             self.feet_on_ground,
        }


# ── Parser ────────────────────────────────────────────────────────────────────

class VLMActionParser:
    """
    Single VLM call: image + text → List[Keyframe].

    Usage
    -----
        vlm = VLMActionParser(provider="anthropic")
        keyframes = vlm.parse_keyframes(
            text="walk to the chair and sit down",
            image_path="scene.jpg",
            n_keyframes=3,
        )
        vlm.release_gpu()
    """

    def __init__(
        self,
        provider: str = "local",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        device: str = "cpu",
    ):
        """
        Args:
            provider:  "local" | "anthropic" | "openai"
            model:     model name/path; provider default used if None
            api_key:   API key (or set ANTHROPIC_API_KEY / OPENAI_API_KEY env var)
            device:    "cpu" | "cuda" | "mps"  (local models only)
        """
        self.provider   = provider.lower()
        self.device     = device
        self.model_name = model
        self.api_key    = api_key

        if self.provider == "local":
            self._init_local()
        elif self.provider == "anthropic":
            self._init_anthropic()
        elif self.provider == "openai":
            self._init_openai()
        else:
            raise ValueError(f"Unknown provider: {provider!r}")

    # ── GPU cleanup ───────────────────────────────────────────────────────────

    def release_gpu(self):
        """Free GPU memory. No-op for API providers."""
        if self.provider != "local":
            return
        print("Releasing VLM from GPU...")
        self.model     = None
        self.processor = None
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        print("✓ VLM GPU memory released")

    # ── Public API ────────────────────────────────────────────────────────────

    def parse_keyframes(
        self,
        text: str,
        image_path: Optional[str] = None,
    ) -> List[Keyframe]:
        """
        Single VLM call: text + image → N Keyframe objects, one per sentence.

        The input text is split into sentences. Each sentence describes a
        single interaction. The VLM produces exactly one keyframe per sentence,
        in the order the sentences appear.

        Examples
        --------
        Single-interaction:
          "walk to the chair and sit down"
          → 1 keyframe: sit on chair

        Multi-interaction:
          "Walk forward and sit on the sofa. Stand up and grab the yellow bottle."
          → 2 keyframes:  KF1 sit on sofa,  KF2 grab yellow bottle

        Walking is handled entirely by the trajectory planner (Stage 4) — the
        keyframes only describe the interaction poses themselves.

        Args:
            text:       High-level description, one sentence per interaction.
            image_path: Scene image path (used for orientation reasoning).

        Returns:
            List[Keyframe] of length = number of sentences in `text`.
        """
        sentences = self._split_sentences(text)
        if not sentences:
            raise ValueError(f"No sentences found in text: {text!r}")

        n_kf = len(sentences)
        print(f"[VLM] {n_kf} sentence(s) → {n_kf} keyframe(s)")
        for i, s in enumerate(sentences, 1):
            print(f"      KF{i}: {s}")

        prompt = self._build_prompt(sentences, image_path)
        # Roughly 600–800 tokens per keyframe; cap to stay within model limits
        max_tokens = min(800 * n_kf, 4096)
        response = self._call_vlm(prompt, image_path, max_new_tokens=max_tokens)
        kfs = self._parse_response(response)

        # Validate count — truncate if VLM produced too many.
        # If too few, return what we got rather than fabricating.
        if len(kfs) != n_kf:
            print(f"[VLM] ⚠  expected {n_kf} keyframes, got {len(kfs)}.")
            if len(kfs) > n_kf:
                kfs = kfs[:n_kf]

        # Re-number sequentially in case the VLM reused IDs
        for i, kf in enumerate(kfs, 1):
            kf.keyframe_id = i
        return kfs

    # ── Sentence splitting ────────────────────────────────────────────────────

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """
        Split text into sentences on . ! ? while preserving content.
        - Handles multiple spaces / newlines around delimiters
        - Drops empty fragments
        - Returns the whole text as 1 sentence if no terminator present
        """
        import re
        parts = re.split(r"[.!?]+", text)
        return [p.strip() for p in parts if p.strip()]

    # ── Prompt ────────────────────────────────────────────────────────────────

    def _build_prompt(
        self,
        sentences: List[str],
        image_path: Optional[str],
    ) -> str:
        n_kf = len(sentences)
        # Render the per-sentence index list
        sentence_block = "\n".join(
            f'  Sentence {i+1}:  "{s}"' for i, s in enumerate(sentences)
        )

        prompt = f"""
You are a motion planning expert for a human-object interaction system.

TASK
====
Given a scene image and a high-level description of what a person will do,
generate exactly {n_kf} keyframe(s) — ONE per sentence in the input.

Each keyframe describes the interaction pose of that sentence — the moment the
person physically contacts the target object for that step.

The walk trajectory between keyframes is handled by a separate path planner
— you do NOT describe walking keyframes. Focus entirely on the interaction
pose for each sentence.

The person's starting position is the camera viewpoint (bottom-center of image).

========================================================
INPUT  —  {n_kf} SENTENCE(S)
========================================================
{sentence_block}

You must produce exactly {n_kf} keyframe(s):
- Keyframe 1 corresponds to Sentence 1
- Keyframe {n_kf} corresponds to Sentence {n_kf}
The order MUST match the order of the sentences. Keyframes describe the
final interaction state of each sentence — not the walking step inside it.

{"A scene image is provided. Carefully analyse it before generating the keyframes." if image_path else "No image provided — reason from text only."}

For each sentence identify:
1. The target object name and which specific part will be contacted.
2. Which body part makes contact (hand, gluteus, back, feet, etc.).
3. The facing direction of the person at the moment of interaction with the target object.
4. The exact verb describing the interaction (sit, grab, lean, reach, open, etc.).

========================================================
FACING DIRECTION
========================================================
Output exactly ONE of:
- "forward"        → facing away from camera (toward image center)
- "forward_left"   → facing away and slightly toward image left
- "forward_right"  → facing away and slightly toward image right
- "left"           → facing directly toward image left
- "right"          → facing directly toward image right
- "backward"       → facing toward the camera

Rules:
- If sitting and facing the room → "backward"
- If interacting with side object → "left" or "right"
- Facing direction MUST match the interaction alignment.

========================================================
KEYFRAME FIELDS  (one entry per sentence)
========================================================
contact_type = "object"

Each keyframe represents the person contacting the target object of that sentence.

Fields:
- keyframe_id:      1, 2, 3, ... matching sentence order
- contact_type:     "object"
- verb:             sit | lean | grab | reach | place | kneel | open | push | etc.
- body_part:        gluteus | back | thighs | L_Hand | R_Hand | feet | L_Leg | R_Leg
- target_object:    exact object name from scene (e.g. "yellow cup", "black sofa")
- target_part:      specific contacted part (seat | backrest | handle | surface | rim | etc.)
                    use "" if no specific part applies
- description:      One sentence describing the body contact and object part touched.
                    Start with the action, e.g. "Person sitting on the seat of the black sofa"
- facing_direction: chosen from the list above

========================================================
FLUX PROMPT  (per keyframe)
========================================================
Generate a flux_prompt for Flux.1-Kontext image editing for EACH keyframe.

Rules:
- Start with: "Insert exactly one realistic full-body adult person ..."
- Fully visible head-to-toe (not cropped)
- Describe exact body pose at the moment of contact
- Describe precise placement using visible landmarks
- NEVER modify, relight, remove, or alter the scene
- Under 60 words, plain string only

========================================================
KIMODO PROMPTS  (per keyframe)
========================================================
For each keyframe generate two Kimodo motion-generation prompts:

kimodo_walk_prompt:
  Describes the walking approach to the target object FOR THAT SENTENCE.
  - Start with "A person"
  - One behavior: walking toward the target
  - Medium detail, mention what they walk toward
  - Example: "A person walks across the room toward the yellow cup on the floor"

kimodo_interaction_prompt:
  Describes the full sequence FOR THAT SENTENCE, self-contained.
  - Start with "A person"
  - Walk context + interaction (two behaviors max)
  - Self-contained with enough context
  - Example: "A person walks forward and bends down to pick up a yellow cup from the floor"

For multi-keyframe sequences, treat each keyframe independently — the
person's previous state (e.g. "stand up first") can be implied in the walk
prompt of the next keyframe if needed (e.g. "A person stands up and walks
toward the yellow bottle").

Kimodo is trained on: locomotion, everyday activities, object interactions
(sit, grab, lean, reach, open), dancing, and common styles.
Keep prompts within these categories.

========================================================
FEET ON GROUND  (per keyframe)
========================================================
feet_on_ground: true | false

Does the person have both feet on the floor at the moment of interaction?

true  — feet are on the ground (standing, bending down, reaching forward, leaning)
false — one or both feet are off the ground or not load-bearing
        (sitting on a chair/sofa, kneeling with raised feet, crouching,
         lying down, perching on an elevated surface)

Use the verb and body_part to decide:
- grab / reach / bend / lean / push / open  → almost always true
- sit / seat / kneel / crouch / lie         → almost always false
- When uncertain, default to true

========================================================
OUTPUT FORMAT
========================================================
Return ONLY a valid JSON array with exactly {n_kf} object(s).
No explanation. No markdown. No extra keys. No text before or after.

Start with [ and end with ].
"""
        return prompt


    # ── Response parser ───────────────────────────────────────────────────────

    def _parse_response(self, response: str) -> List[Keyframe]:
        data = self._extract_json(response)
        keyframes = []
        for i, item in enumerate(data):
            
            facing_direction = item.get("facing_direction", "forward")
            # Safe fallback if model outputs something unexpected
            orientation_angle = FACING_TO_ANGLE.get(
                facing_direction.lower(), 180.0
            )
        
            kf = Keyframe(
                keyframe_id=item.get("keyframe_id", i + 1),
                description=item.get("description", ""),
                contact_type=item.get("contact_type", "object"),
                verb=item["verb"],
                body_part=item["body_part"],
                target_object=item["target_object"],
                target_part=item.get("target_part") or None,
                orientation_angle=orientation_angle,
                flux_prompt=(item.get("flux_prompt") or "").strip(),
                kimodo_walk_prompt=(item.get("kimodo_walk_prompt") or "").strip(),
                kimodo_interaction_prompt=(item.get("kimodo_interaction_prompt") or "").strip(),
                feet_on_ground=bool(item.get("feet_on_ground", True)),
            )
            keyframes.append(kf)
        return keyframes

    # ── VLM call dispatcher ───────────────────────────────────────────────────

    def _call_vlm(
        self,
        prompt: str,
        image_path: Optional[str],
        max_new_tokens: int = 1200,
    ) -> str:
        if self.provider == "local":
            return self._call_local(prompt, image_path, max_new_tokens)
        elif self.provider == "anthropic":
            return self._call_anthropic(prompt, image_path, max_new_tokens)
        else:
            return self._call_openai(prompt, image_path, max_new_tokens)

    # ── Local model ───────────────────────────────────────────────────────────

    def _init_local(self):
        if self.model_name is None:
            self.model_name = "Qwen/Qwen3-VL-8B-Instruct"
        print(f"Loading local VLM: {self.model_name}  (device={self.device})")
        try:
            from transformers import AutoProcessor
            import torch
            self.processor = AutoProcessor.from_pretrained(
                self.model_name, trust_remote_code=True)
            if "Qwen" in self.model_name or "qwen" in self.model_name.lower():
                from transformers import Qwen3VLForConditionalGeneration
                self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                    self.model_name,
                    dtype=torch.float16 if self.device != "cpu" else torch.float32,
                    device_map="auto" if self.device != "cpu" else None,
                    trust_remote_code=True,
                )
            else:
                from transformers import AutoModel
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    dtype=torch.float16 if self.device != "cpu" else torch.float32,
                    device_map="auto" if self.device != "cpu" else None,
                    trust_remote_code=True,
                )
            if self.device == "cpu":
                self.model = self.model.to("cpu")
            print(f"✓ Loaded: {self.model_name}")
        except ImportError as e:
            raise ImportError(f"pip install transformers torch accelerate\n{e}")

    def _call_local(self, prompt, image_path, max_new_tokens):
        from PIL import Image
        import torch

        if image_path:
            image = Image.open(image_path).convert("RGB")
            if "Qwen" in self.model_name:
                messages = [{"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text",  "text":  prompt},
                ]}]
            else:
                messages = [{"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ]}]
        else:
            messages = [{"role": "user", "content": prompt}]

        if "Qwen" in self.model_name:
            text   = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            inputs = (
                self.processor(text=[text], images=[image],
                                padding=True, return_tensors="pt")
                if image_path else
                self.processor(text=[text], padding=True, return_tensors="pt")
            )
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            print("  Generating keyframes...")
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None, top_p=None, top_k=None,
                )
            print("  ✓ Done.")
            generated_ids = [out[len(inp):]
                             for inp, out in zip(inputs["input_ids"], outputs)]
            return self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

        else:  # llava / generic
            inputs = (
                self.processor(text=prompt, images=image, return_tensors="pt")
                if image_path else
                self.processor(text=prompt, return_tensors="pt")
            ).to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False)
            return self.processor.batch_decode(outputs, skip_special_tokens=True)[0]

    # ── Anthropic ─────────────────────────────────────────────────────────────

    def _init_anthropic(self):
        self.model_name = self.model_name or "claude-sonnet-4-5-20250929"
        self.api_key    = self.api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Set ANTHROPIC_API_KEY environment variable")
        try:
            from anthropic import Anthropic
            self.client = Anthropic(api_key=self.api_key)
        except ImportError:
            raise ImportError("pip install anthropic")

    def _call_anthropic(self, prompt, image_path, max_new_tokens):
        import base64
        from pathlib import Path
        content = []
        if image_path:
            img_data = Path(image_path).read_bytes()
            img_b64  = base64.standard_b64encode(img_data).decode("utf-8")
            ext      = Path(image_path).suffix.lower()
            mime     = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                        ".png": "image/png",  ".webp": "image/webp"}.get(ext, "image/jpeg")
            content.append({"type": "image",
                             "source": {"type": "base64",
                                        "media_type": mime, "data": img_b64}})
        content.append({"type": "text", "text": prompt})
        resp = self.client.messages.create(
            model=self.model_name, max_tokens=max_new_tokens,
            messages=[{"role": "user", "content": content}])
        return resp.content[0].text

    # ── OpenAI ────────────────────────────────────────────────────────────────

    def _init_openai(self):
        self.model_name = self.model_name or "gpt-4o"
        self.api_key    = self.api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("Set OPENAI_API_KEY environment variable")
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("pip install openai")

    def _call_openai(self, prompt, image_path, max_new_tokens):
        import base64
        from pathlib import Path
        content = []
        if image_path:
            img_data = Path(image_path).read_bytes()
            img_b64  = base64.standard_b64encode(img_data).decode("utf-8")
            ext      = Path(image_path).suffix.lower()
            mime     = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                        ".png": "image/png",  ".webp": "image/webp"}.get(ext, "image/jpeg")
            content.append({"type": "image_url",
                             "image_url": {"url": f"data:{mime};base64,{img_b64}"}})
        content.append({"type": "text", "text": prompt})
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_new_tokens)
        return resp.choices[0].message.content

    # ── JSON extraction ───────────────────────────────────────────────────────

    def _extract_json(self, response: str) -> list:
        response = response.strip()

        # Strip markdown fences
        if response.startswith("```"):
            lines    = response.split("\n")
            response = "\n".join(lines[1:-1]) if len(lines) > 2 else response
            if response.lstrip().startswith("json"):
                response = response.lstrip()[4:].strip()

        # The prompt ends with "[" so the VLM may return just the array contents
        # without the opening bracket — prepend it if missing
        if not response.lstrip().startswith("["):
            response = "[" + response

        # Isolate the outermost JSON array
        if "[" in response:
            response = response[response.find("["):]
        if "]" in response:
            response = response[:response.rfind("]") + 1]

        # Detect garbage output from broken local models
        if len(response) > 10 and len(set(response)) < 5:
            raise ValueError(
                f"VLM produced garbage ({len(set(response))} unique chars). "
                "Try --vlm-provider anthropic or openai.")

        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            print(f"Warning: JSON parse error: {e}")
            print(f"Response snippet: {response[:400]}...")
            raise ValueError(
                f"Failed to parse VLM response as JSON: {e}\n"
                "Tip: local VLMs can struggle with structured output. "
                "Try --vlm-provider anthropic or openai.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="image + text → keyframe plan  (single VLM call)")
    ap.add_argument("-t", "--text",  required=True,
                    help='e.g. "walk to the chair and sit down"')
    ap.add_argument("-i", "--image", help="Scene image path")
    ap.add_argument("--provider",
                    choices=["local", "anthropic", "openai"], default="local")
    ap.add_argument("--model",       help="Model name or path")
    ap.add_argument("--device",      default="cpu")
    args = ap.parse_args()

    print(f"\n{'='*60}")
    print(f"VLM Keyframe Parser  ({args.provider})")
    print(f"{'='*60}")
    print(f"  text:    {args.text}")
    print(f"  image:   {args.image or '(none)'}")
    # print(f"  output:  3 keyframes (approach / near / interaction)\n")

    vlm = VLMActionParser(
        provider=args.provider, model=args.model, device=args.device)

    keyframes = vlm.parse_keyframes(
        text=args.text,
        image_path=args.image,
    )

    print(f"\n✓ {len(keyframes)} keyframes:\n")
    for kf in keyframes:
        print(f"  {kf}")
        if kf.flux_prompt:
            print(f"       Flux: {kf.flux_prompt}\n")

    vlm.release_gpu()


if __name__ == "__main__":
    main()