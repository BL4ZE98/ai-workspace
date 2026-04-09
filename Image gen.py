import asyncio
import base64
import io
import traceback
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder=".")
CORS(app)

# ─── Style prompt enhancers ────────────────────────────────────────────────────
STYLE_MODIFIERS = {
    "anime": (
        "anime style, cel-shaded, vibrant colors, Studio Ghibli inspired, "
        "detailed linework, expressive characters, dynamic composition, "
        "soft lighting, 4k resolution, masterpiece"
    ),
    "realistic": (
        "photorealistic, ultra-detailed, DSLR photo, natural lighting, "
        "sharp focus, 8k resolution, RAW photo, film grain, cinematic depth of field"
    ),
    "cinematic": (
        "cinematic shot, anamorphic lens, dramatic lighting, movie still, "
        "epic composition, color graded, bokeh, wide angle, award-winning cinematography"
    ),
    "fantasy": (
        "fantasy art, magical atmosphere, ethereal glow, intricate details, "
        "concept art, epic scale, dramatic sky, mystical elements, digital painting, artstation"
    ),
}

TEXT_SYSTEM_PROMPTS = {
    "story": (
        "You are a creative writer specializing in anime-style and cinematic narratives. "
        "Write detailed, immersive stories with vivid world-building, compelling characters, "
        "and dramatic plot beats. Use evocative language and include dialogue. "
        "Keep stories between 300-500 words unless specified otherwise."
    ),
    "caption": (
        "You are a social media expert who writes viral captions. "
        "Create short, punchy, engaging captions with relevant emojis and hashtags. "
        "Use hooks, cliffhangers, or humor. Write 3 caption variants, each on a new line, "
        "labeled as Option 1, Option 2, Option 3."
    ),
    "script": (
        "You are a YouTube Shorts and Instagram Reels scriptwriter. "
        "Write punchy, fast-paced scripts for 30-60 second videos. "
        "Format: Hook (5s) → Main Content (20-40s) → CTA (5s). "
        "Include [VISUAL CUE] markers. Keep it conversational and engaging."
    ),
}

ENHANCE_SYSTEM = (
    "You are a prompt engineering expert for AI image generation. "
    "Given a basic prompt, expand it into a rich, detailed, cinematic image generation prompt. "
    "Add: lighting details, camera angle, art style, mood, atmosphere, color palette, "
    "technical details (lens, resolution), and artistic references. "
    "Output ONLY the enhanced prompt — no explanation, no labels, no preamble. "
    "Keep it under 200 words."
)

# ─── Helpers ───────────────────────────────────────────────────────────────────

def build_style_prompt(prompt: str, style: str) -> str:
    modifier = STYLE_MODIFIERS.get(style, STYLE_MODIFIERS["realistic"])
    return f"{prompt}, {modifier}"


async def _generate_text_async(system: str, prompt: str) -> str:
    from perchance import TextGenerator
    collected = []
    async with TextGenerator() as gen:
        async for chunk in gen.stream(f"[SYSTEM]{system}[/SYSTEM]\n\n{prompt}"):
            collected.append(chunk)
    return "".join(collected)


async def _generate_image_async(prompt: str):
    from perchance import ImageGenerator
    async with ImageGenerator() as gen:
        result = await gen.image(prompt, shape="portrait")
        binary = await result.download()
    return binary


async def _generate_images_async(prompt: str, count: int = 3):
    from perchance import ImageGenerator
    images = []
    async with ImageGenerator() as gen:
        for _ in range(count):
            result = await gen.image(prompt, shape="portrait")
            binary = await result.download()
            images.append(binary)
    return images


def run_async(coro):
    """Run an async coroutine from sync Flask context."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/generate-text", methods=["POST"])
def generate_text():
    try:
        data = request.get_json(force=True)
        mode = data.get("mode", "story")
        prompt = data.get("prompt", "").strip()

        if not prompt:
            return jsonify({"error": "Prompt is required"}), 400
        if mode not in TEXT_SYSTEM_PROMPTS:
            return jsonify({"error": f"Invalid mode. Choose from: {list(TEXT_SYSTEM_PROMPTS.keys())}"}), 400

        system = TEXT_SYSTEM_PROMPTS[mode]
        result = run_async(_generate_text_async(system, prompt))
        return jsonify({"result": result})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/generate-image", methods=["POST"])
def generate_image():
    try:
        data = request.get_json(force=True)
        prompt = data.get("prompt", "").strip()
        style = data.get("style", "realistic")
        count = min(int(data.get("count", 1)), 3)

        if not prompt:
            return jsonify({"error": "Prompt is required"}), 400

        enhanced = build_style_prompt(prompt, style)

        if count > 1:
            binaries = run_async(_generate_images_async(enhanced, count))
            images = []
            for binary in binaries:
                binary.seek(0)
                b64 = base64.b64encode(binary.read()).decode("utf-8")
                images.append(f"data:image/jpeg;base64,{b64}")
            return jsonify({"images": images, "enhanced_prompt": enhanced})
        else:
            binary = run_async(_generate_image_async(enhanced))
            binary.seek(0)
            b64 = base64.b64encode(binary.read()).decode("utf-8")
            image_data = f"data:image/jpeg;base64,{b64}"
            return jsonify({"image": image_data, "images": [image_data], "enhanced_prompt": enhanced})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/enhance-prompt", methods=["POST"])
def enhance_prompt():
    try:
        data = request.get_json(force=True)
        prompt = data.get("prompt", "").strip()

        if not prompt:
            return jsonify({"error": "Prompt is required"}), 400

        result = run_async(_generate_text_async(ENHANCE_SYSTEM, prompt))
        return jsonify({"result": result})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "AI Creator Workspace is running"})


if __name__ == "__main__":
    print("🚀 AI Creator Workspace starting on http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000, threaded=True)
