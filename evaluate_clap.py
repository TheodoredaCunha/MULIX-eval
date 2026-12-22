"""LAION CLAP baseline for the same MusicBench retrieval tasks as MuLiX."""
from evaluate_retrieval import CAPTION_TOKENS, main


class ClapEncoder:
    checkpoint = "laion/clap-htsat-unfused"
    revision = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
    name = f"{checkpoint}@{revision}"
    prefix = "musicbench_clap"

    def __init__(self, device):
        from transformers import ClapModel, ClapProcessor

        self.device = device
        self.processor = ClapProcessor.from_pretrained(self.checkpoint, revision=self.revision)
        self.model = ClapModel.from_pretrained(self.checkpoint, revision=self.revision).eval().to(device)

    def encode_text(self, texts, captions):
        tokens = self.processor.tokenizer(
            texts, padding=True, truncation=True, max_length=CAPTION_TOKENS,
            return_tensors="pt", return_token_type_ids=False,
        ).to(self.device)
        return self.model.get_text_features(**tokens)

    def encode_audio(self, source):
        import soundfile as sf
        import torch
        from torch.nn.functional import normalize
        from torchaudio.functional import resample

        extractor = self.processor.feature_extractor
        rate = extractor.sampling_rate
        total = None
        # Avoid CLAP's random crop on long recordings. Weight each embedding
        # by the original frame count, including a short final window.
        with sf.SoundFile(source) as stream:
            frames = round(extractor.nb_max_samples * stream.samplerate / rate)
            for block in stream.blocks(blocksize=frames, dtype="float32", always_2d=True):
                mono = torch.from_numpy(block.mean(axis=1))
                samples = resample(mono, stream.samplerate, rate)[:extractor.nb_max_samples]
                inputs = extractor(samples.numpy(), sampling_rate=rate, return_tensors="pt")
                embedding = self.model.get_audio_features(**inputs.to(self.device))
                weighted = normalize(embedding) * len(block)
                total = weighted if total is None else total + weighted
        if total is None:
            raise ValueError("Empty audio file")
        return normalize(total)


if __name__ == "__main__":
    main(ClapEncoder)
