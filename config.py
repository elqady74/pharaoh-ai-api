import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    MODEL_PATH = os.getenv(
        "MODEL_PATH",
        "runwayml/stable-diffusion-v1-5"
    )

    VAE_PATH = os.getenv(
        "VAE_PATH",
        "stabilityai/sd-vae-ft-mse"
    )

    DEVICE = "cuda" if os.getenv("DEVICE", "cuda") == "cuda" else "cpu"

    PORT = int(os.getenv("PORT", 7860))

    HOST = os.getenv("HOST", "0.0.0.0")

    GOLD = (218, 165, 32, 220)
    DARK_GOLD = (184, 134, 11, 220)
    LAPIS = (15, 82, 186, 220)
    RED = (183, 65, 14, 220)

    PHARAOH_PROMPT = (
        "portrait of ancient Egyptian pharaoh king, "
        "wearing blue khepresh crown, golden nemes headdress with uraeus cobra, "
        "elaborate golden usekh collar necklace with lapis lazuli and carnelian, "
        "white linen shendyt kilt, golden armlets, "
        "kohl lined eyes, strong regal expression, "
        "seated on golden throne, hieroglyphic background, "
        "ancient Egyptian art style, ultra detailed, 8k, masterpiece, "
        "warm golden light, papyrus texture background"
    )

    QUEEN_PROMPT = (
        "portrait of ancient Egyptian queen goddess, Nefertiti style, "
        "wearing tall white atef crown with sun disc and cow horns, "
        "golden uraeus cobra on forehead, "
        "elaborate turquoise and gold menat collar necklace, "
        "fine white linen dress with golden belt and sash, "
        "golden armlets and bracelets, "
        "kohl lined eyes with green eyeshadow, "
        "serene divine expression, lotus flowers in background, "
        "ancient Egyptian art style, ultra detailed, 8k, masterpiece"
    )

    NEGATIVE_PROMPT = (
        "modern clothing, western style, ugly, deformed, blurry, "
        "low quality, cartoon, anime, bad anatomy, "
        "extra limbs, watermark, text"
    )


config = Config()