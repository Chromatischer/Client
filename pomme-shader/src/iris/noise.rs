//! `noisetex`: the pack's `texture.noise`, or random texels in its place.

use std::io::Cursor;
use std::sync::Arc;

use image::{ImageFormat, ImageReader};

/// The widest and tallest `noisetex`, which every device can make.
pub const MAX_SIDE: u32 = 4096;
/// `noiseTextureResolution`'s default.
pub const DEFAULT_SIDE: u32 = 256;

/// RGBA8 texels, top row first, read filtered and repeating.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoiseTexture {
    pub width: u32,
    pub height: u32,
    pub pixels: Arc<[u8]>,
}

impl NoiseTexture {
    /// The PNG in `bytes`, unless it's larger than [`MAX_SIDE`], which its
    /// header tells before anything is allocated for it.
    pub fn decode(bytes: &[u8]) -> Result<Self, image::ImageError> {
        let mut reader = ImageReader::with_format(Cursor::new(bytes), ImageFormat::Png);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_SIDE);
        limits.max_image_height = Some(MAX_SIDE);
        reader.limits(limits);
        let image = reader.decode()?.into_rgba8();
        Ok(Self {
            width: image.width(),
            height: image.height(),
            pixels: image.into_raw().into(),
        })
    }

    /// Iris's stand-in for a pack without one: opaque random colors, `side`
    /// texels each way, the same every time.
    pub fn random(side: u32) -> Self {
        let side = side.clamp(1, MAX_SIDE);
        let mut rng = fastrand::Rng::with_seed(0x5eed);
        let pixels = (0..side * side)
            .flat_map(|_| (rng.u32(..) | 0xFF00_0000).to_le_bytes())
            .collect();
        Self {
            width: side,
            height: side,
            pixels,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(image: &image::DynamicImage) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        image.write_to(&mut out, ImageFormat::Png).unwrap();
        out.into_inner()
    }

    #[test]
    fn images_keep_their_size_and_texels() {
        let rgba = image::RgbaImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let noise = NoiseTexture::decode(&png(&rgba.into())).unwrap();
        assert_eq!((noise.width, noise.height), (2, 1));
        assert_eq!(noise.pixels[..], [1, 2, 3, 4, 5, 6, 7, 8]);

        let gray = image::GrayImage::from_raw(1, 1, vec![9]).unwrap();
        let noise = NoiseTexture::decode(&png(&gray.into())).unwrap();
        assert_eq!(noise.pixels[..], [9, 9, 9, 255]);
    }

    #[test]
    fn bad_images_are_refused() {
        let tall = image::GrayImage::new(1, MAX_SIDE + 1);
        assert!(NoiseTexture::decode(&png(&tall.into())).is_err());
        let mut cut = png(&image::GrayImage::new(64, 64).into());
        cut.truncate(cut.len() / 2);
        assert!(NoiseTexture::decode(&cut).is_err());
        assert!(NoiseTexture::decode(b"GIF89a").is_err());
        assert!(NoiseTexture::decode(b"").is_err());
    }

    #[test]
    fn random_texels_are_opaque_and_bounded() {
        let noise = NoiseTexture::random(8);
        assert_eq!((noise.width, noise.height), (8, 8));
        assert_eq!(noise.pixels.len(), 8 * 8 * 4);
        assert!(noise.pixels.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        assert_eq!(noise, NoiseTexture::random(8));
        assert_eq!(NoiseTexture::random(0).width, 1);
        assert_eq!(NoiseTexture::random(u32::MAX).width, MAX_SIDE);
    }
}
