"""
Image Generation Brain
=======================
Stable Diffusion XL Turbo (local, MPS) + DALL-E API fallback.
M4 Pro 24GB: SDXL Turbo ~5-15s per 512x512 image.
"""
import os
import io
import base64
import asyncio
import uuid
from pathlib import Path

GENERATED_DIR = Path(__file__).parent / "data" / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)


class ImageBrain:
    """Multi-backend image generation."""

    def __init__(self):
        self._sd_pipe = None
        self._sd_available = False
        self._dalle_available = False
        self._openai_client = None
        self._init_backends()

    def _init_backends(self):
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key:
            try:
                import openai
                self._openai_client = openai.OpenAI(api_key=api_key)
                self._dalle_available = True
                print("ImageBrain: DALL-E backend aktif")
            except Exception:
                pass

        try:
            import torch
            if torch.backends.mps.is_available() or torch.cuda.is_available():
                self._sd_available = True
                print("ImageBrain: Stable Diffusion backend kullanilabilir (lazy load)")
        except Exception:
            pass

        if not self._sd_available and not self._dalle_available:
            print("ImageBrain: Ollama fallback modu (gorsel aciklama)")

    def _load_sd_pipeline(self):
        """Lazy-load SDXL Turbo (ilk kullanimda yukler, ~4GB VRAM)."""
        if self._sd_pipe is not None:
            return

        import torch
        from diffusers import AutoPipelineForText2Image

        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        print("ImageBrain: SDXL Turbo yukleniyor (ilk sefer yavas olabilir)...")
        self._sd_pipe = AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sdxl-turbo",
            torch_dtype=dtype,
            variant="fp16" if device == "cuda" else None,
        )
        self._sd_pipe = self._sd_pipe.to(device)
        if hasattr(self._sd_pipe, "enable_attention_slicing"):
            self._sd_pipe.enable_attention_slicing()
        print(f"ImageBrain: SDXL Turbo hazir ({device})")

    async def generate(self, prompt: str, width: int = 512, height: int = 512, steps: int = 4) -> dict:
        """
        Resim uret. Once DALL-E, sonra SDXL Turbo, en son Ollama aciklama.
        Returns: {"image_path": str, "image_base64": str, "backend": str, "prompt": str}
        """
        if self._dalle_available:
            return await self._generate_dalle(prompt, width, height)

        if self._sd_available:
            return await asyncio.to_thread(self._generate_sd, prompt, width, height, steps)

        return await self._generate_description(prompt)

    async def _generate_dalle(self, prompt: str, width: int, height: int) -> dict:
        """DALL-E 3 ile resim uret."""
        try:
            size = "1024x1024"
            if width <= 512 and height <= 512:
                size = "1024x1024"

            response = await asyncio.to_thread(
                self._openai_client.images.generate,
                model="dall-e-3",
                prompt=prompt,
                size=size,
                quality="standard",
                n=1,
                response_format="b64_json",
            )

            b64 = response.data[0].b64_json
            img_bytes = base64.b64decode(b64)
            filename = f"{uuid.uuid4().hex[:12]}.png"
            filepath = GENERATED_DIR / filename
            filepath.write_bytes(img_bytes)

            return {
                "image_path": str(filepath),
                "image_base64": b64,
                "backend": "dall-e-3",
                "prompt": prompt,
                "filename": filename,
            }
        except Exception as e:
            if self._sd_available:
                return await asyncio.to_thread(self._generate_sd, prompt, width, height, 4)
            return {"error": str(e), "backend": "dall-e-3", "prompt": prompt}

    def _generate_sd(self, prompt: str, width: int, height: int, steps: int) -> dict:
        """SDXL Turbo ile yerel resim uret."""
        try:
            self._load_sd_pipeline()
            from diffusers.utils import make_image_grid
            import torch

            image = self._sd_pipe(
                prompt=prompt,
                num_inference_steps=steps,
                guidance_scale=0.0,
                width=width,
                height=height,
            ).images[0]

            filename = f"{uuid.uuid4().hex[:12]}.png"
            filepath = GENERATED_DIR / filename
            image.save(str(filepath))

            buf = io.BytesIO()
            image.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()

            return {
                "image_path": str(filepath),
                "image_base64": b64,
                "backend": "sdxl-turbo",
                "prompt": prompt,
                "filename": filename,
            }
        except Exception as e:
            return {"error": str(e), "backend": "sdxl-turbo", "prompt": prompt}

    async def _generate_description(self, prompt: str) -> dict:
        """Resim uretilemiyorsa, gorsel aciklama uret."""
        description = (
            f"[Gorsel Aciklama] '{prompt}' icin resim uretmek isterdim ama su an aktif bir "
            f"resim motorum yok. OPENAI_API_KEY ayarlayarak DALL-E'yi aktif edebilir "
            f"veya SDXL Turbo'yu MPS uzerinde kullanabilirsin."
        )
        return {
            "description": description,
            "backend": "text-fallback",
            "prompt": prompt,
        }

    def get_status(self) -> dict:
        """Resim motoru durumu."""
        return {
            "dalle_available": self._dalle_available,
            "sd_available": self._sd_available,
            "sd_loaded": self._sd_pipe is not None,
            "backends": [
                b for b in ["dall-e-3", "sdxl-turbo", "text-fallback"]
                if (b == "dall-e-3" and self._dalle_available)
                or (b == "sdxl-turbo" and self._sd_available)
                or b == "text-fallback"
            ],
        }
