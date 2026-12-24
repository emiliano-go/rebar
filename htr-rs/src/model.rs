//! TrOCR-small ONNX encoder/decoder wrapper built on tract.
//!
//! The encoder is a DeiT-small ViT (384x384 RGB -> 578 x 384 hidden states);
//! the decoder is a 6-layer causal transformer with cross-attention over those
//! states. Both are plain ONNX and run on the CPU through tract, so the organ
//! needs no Python, no torch and no onnxruntime shared library.

use std::path::{Path, PathBuf};

use image::imageops::FilterType;
use image::GrayImage;
use tract_onnx::prelude::*;

use crate::tokenizer::UnigramTokenizer;

/// Everything the recognizer needs on disk.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub encoder_path: PathBuf,
    pub decoder_path: PathBuf,
    pub tokenizer_path: PathBuf,
    /// Square input side expected by the encoder (384 for TrOCR-small).
    pub image_size: u32,
    /// Encoder patch size (16): used to size the patch grid.
    pub patch_size: u32,
    /// Hidden width of the encoder output (384 for DeiT-small).
    pub encoder_hidden: usize,
    /// Special tokens.
    pub decoder_start_id: i64,
    pub eos_id: i64,
    pub pad_id: i64,
    pub unk_id: i64,
    pub max_new_tokens: usize,
    pub beam_width: usize,
    pub length_penalty: f32,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            encoder_path: PathBuf::new(),
            decoder_path: PathBuf::new(),
            tokenizer_path: PathBuf::new(),
            image_size: 384,
            patch_size: 16,
            encoder_hidden: 384,
            decoder_start_id: 2,
            eos_id: 2,
            pad_id: 1,
            unk_id: 3,
            max_new_tokens: 48,
            beam_width: 1,
            length_penalty: 1.0,
        }
    }
}

impl ModelConfig {
    /// Resolve a model directory holding the standard export names:
    /// `onnx/encoder_model.onnx`, `onnx/decoder_model.onnx`, `tokenizer.json`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Self {
        let dir = dir.as_ref();
        let mut cfg = Self::default();
        cfg.encoder_path = dir.join("onnx/encoder_model.onnx");
        cfg.decoder_path = dir.join("onnx/decoder_model.onnx");
        cfg.tokenizer_path = dir.join("tokenizer.json");
        cfg
    }

    pub fn is_complete(&self) -> bool {
        self.encoder_path.is_file() && self.decoder_path.is_file() && self.tokenizer_path.is_file()
    }

    /// Number of encoder positions for this image size: the patch grid plus
    /// DeiT's cls and distillation tokens.
    pub fn patch_count(&self) -> usize {
        let grid = (self.image_size / self.patch_size) as usize;
        grid * grid + 2
    }
}

type Runnable = std::sync::Arc<TypedRunnableModel>;

/// A loaded recognizer: encoder plan, decoder plan, tokenizer and config.
pub struct HtrModel {
    encoder: Runnable,
    decoder: Runnable,
    pub tokenizer: UnigramTokenizer,
    pub config: ModelConfig,
}

impl HtrModel {
    pub fn load(config: ModelConfig) -> TractResult<Self> {
        let tokenizer = UnigramTokenizer::from_file(&config.tokenizer_path)
            .map_err(|e| TractError::msg(format!("tokenizer: {e}")))?;
        let side = config.image_size as usize;
        let encoder = tract_onnx::onnx()
            .model_for_path(&config.encoder_path)?
            .with_input_fact(0, f32::fact([1, 3, side, side]).into())?
            .into_optimized()?
            .into_runnable()?;
        // The decoder keeps its sequence axis symbolic: one plan serves every
        // generation step instead of re-optimizing per token.
        let decoder = tract_onnx::onnx()
            .model_for_path(&config.decoder_path)?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self {
            encoder,
            decoder,
            tokenizer,
            config,
        })
    }

    /// Preprocess a grayscale line crop into the encoder's NCHW input.
    ///
    /// The crop is padded to a square, resized to 384x384 with bicubic
    /// sampling (what the DeiT image processor does), replicated to three
    /// channels and scaled to [-1, 1] with mean/std 0.5.
    pub fn preprocess(&self, gray: &GrayImage) -> Vec<f32> {
        preprocess_gray(gray, self.config.image_size)
    }

    /// Run the ViT encoder once per line. Returns (1, patches, hidden) flat.
    pub fn encode(&self, gray: &GrayImage) -> TractResult<Vec<f32>> {
        let side = self.config.image_size as usize;
        let input = self.preprocess(gray);
        let tensor: Tensor =
            tract_ndarray::Array4::<f32>::from_shape_vec((1, 3, side, side), input)
                .map_err(|e| TractError::msg(format!("encoder input: {e}")))?
                .into();
        let out = self.encoder.run(tvec!(tensor.into()))?;
        let view = out[0].to_plain_array_view::<f32>()?;
        Ok(view.iter().copied().collect())
    }

    /// One decoder forward pass over the full prefix.
    ///
    /// Returns the logits of the last position only. The ONNX decoder has no
    /// KV-cache inputs, so each step recomputes the prefix; for line-length
    /// sequences (<= 64 tokens) that is cheaper than maintaining six cache
    /// pairs across the FFI boundary.
    pub fn decode_step(
        &self,
        input_ids: &[i64],
        encoder_states: &[f32],
        patches: usize,
    ) -> TractResult<Vec<f32>> {
        let hidden = self.config.encoder_hidden;
        let ids: Tensor =
            tract_ndarray::Array2::<i64>::from_shape_vec((1, input_ids.len()), input_ids.to_vec())
                .map_err(|e| TractError::msg(format!("decoder ids: {e}")))?
                .into();
        let enc: Tensor = tract_ndarray::Array3::<f32>::from_shape_vec(
            (1, patches, hidden),
            encoder_states.to_vec(),
        )
        .map_err(|e| TractError::msg(format!("encoder states: {e}")))?
        .into();
        let out = self.decoder.run(tvec!(ids.into(), enc.into()))?;
        let view = out[0].to_plain_array_view::<f32>()?;
        let shape = view.shape().to_vec();
        if shape.len() != 3 {
            return Err(TractError::msg(format!(
                "decoder logits rank {} != 3",
                shape.len()
            )));
        }
        let (seq, vocab) = (shape[1], shape[2]);
        let flat: Vec<f32> = view.iter().copied().collect();
        let start = (seq - 1) * vocab;
        Ok(flat[start..start + vocab].to_vec())
    }

    /// Convenience: recognize one already-cropped line image with greedy
    /// decoding, returning text and confidence.
    pub fn recognize_line(&self, gray: &GrayImage) -> TractResult<(String, f32)> {
        let enc = self.encode(gray)?;
        let decoded = crate::decode::greedy_decode(
            self,
            &enc,
            self.config.patch_count(),
            self.config.max_new_tokens,
        )?;
        Ok((decoded.text, decoded.confidence))
    }
}

/// Resize to `side`x`side`, replicating to RGB and normalizing with mean/std
/// 0.5. This mirrors the DeiT image processor used to train TrOCR: the line is
/// stretched to the square input, not letterboxed, so a wide line keeps its
/// full height in the patch grid.
pub fn preprocess_gray(gray: &GrayImage, side: u32) -> Vec<f32> {
    let resized = image::imageops::resize(gray, side, side, FilterType::CatmullRom);
    let n = (side * side) as usize;
    let mut out = vec![0f32; 3 * n];
    for (i, px) in resized.pixels().enumerate() {
        let v = (px.0[0] as f32 / 255.0 - 0.5) / 0.5;
        out[i] = v;
        out[n + i] = v;
        out[2 * n + i] = v;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_count_matches_trocr_small() {
        let cfg = ModelConfig::default();
        assert_eq!(cfg.patch_count(), 578);
    }

    #[test]
    fn preprocess_is_nchw_and_normalized() {
        let gray = GrayImage::from_pixel(100, 20, image::Luma([255]));
        let v = preprocess_gray(&gray, 384);
        assert_eq!(v.len(), 3 * 384 * 384);
        assert!((v[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn preprocess_dark_ink_is_negative() {
        let gray = GrayImage::from_pixel(8, 8, image::Luma([0]));
        let v = preprocess_gray(&gray, 8);
        assert!((v[0] + 1.0).abs() < 1e-5);
    }
}
