//! What a shader pack's shadow maps need for the camera's view: every beam of
//! the light that meets the view's frustum, all along. Toward the light it has
//! what casts a shadow into the view; the other way lies what the maps show
//! beside a caster's edge, whose color a pack may blend in there.

use glam::{Vec3, Vec4};

/// The most planes [`beams`] returns: one for each pair of a frustum's planes
/// that face toward the light and away from it.
pub const MAX_BEAM_PLANES: usize = 9;

/// What a shadow pass draws, planes with their normals inward and relative to
/// the eye.
pub struct Casters {
    /// The direction toward the light, whose side of solid blocks is drawn.
    pub toward: Vec3,
    /// The shadow view, which everything drawn is in.
    pub view: [[f32; 4]; 6],
    /// Those of [`beams`] through the camera's view, which sections are in
    /// too, but for the ones that come within `around_eye` blocks of the beam
    /// through the eye.
    pub beams: Vec<[f32; 4]>,
    pub around_eye: f32,
}

/// The planes around the light's beams through the frustum of `view`'s planes,
/// normals inward, with the light in the direction `light`. `view`'s planes
/// are moved out by `margin` blocks first.
pub fn beams(view: &[[f32; 4]; 6], light: Vec3, margin: f32) -> Vec<[f32; 4]> {
    let view = view.map(|plane| Vec4::from_array(plane) + Vec4::W * margin);
    // A beam's points are one of the frustum moved any way along the light, so
    // its planes bound the beams only in the combinations moving that way
    // leaves alone (Fourier-Motzkin elimination of the distance moved).
    let (toward, away): (Vec<Vec4>, Vec<Vec4>) = view
        .into_iter()
        .partition(|plane| plane.truncate().dot(light) >= 0.0);
    let pairs = toward.iter().flat_map(|&a| {
        away.iter().filter_map(move |&b| {
            let plane = a * -b.truncate().dot(light) + b * a.truncate().dot(light);
            let length = plane.truncate().length();
            // Two opposite planes leave nothing to bound.
            (length > 1e-6).then(|| plane / length)
        })
    });
    let planes: Vec<_> = pairs.map(|plane| plane.to_array()).collect();
    debug_assert!(planes.len() <= MAX_BEAM_PLANES);
    planes
}

#[cfg(test)]
mod tests {
    use glam::Mat4;
    use glam::camera::rh::proj::directx::perspective;

    use super::*;
    use crate::renderer::camera::Camera;

    fn inside(planes: &[[f32; 4]], point: Vec3) -> bool {
        planes
            .iter()
            .all(|&plane| Vec4::from_array(plane).dot(point.extend(1.0)) >= 0.0)
    }

    /// Points on a grid around the eye are inside the beams' planes just if
    /// going along the light from there, either way, meets the view.
    #[test]
    fn a_beam_through_the_view_is_in_it_all_along() {
        let view_projection =
            |yaw: f32| perspective(1.2, 1.6, 0.05, 60.0) * Mat4::from_rotation_y(yaw);
        for (yaw, light) in [
            (0.0, Vec3::new(0.3, 0.9, 0.1)),
            (0.4, Vec3::new(0.9, 0.2, -0.3)),
            (2.0, Vec3::new(0.0, 1.0, 0.0)),
            (3.0, Vec3::new(-0.7, 0.1, 0.7)),
        ] {
            let light = light.normalize();
            let view = Camera::planes_from_view_projection(view_projection(yaw));
            let beams = beams(&view, light, 0.0);
            let (mut in_beams, mut close) = (0, 0);
            let grid = (-9..=9).flat_map(|x| {
                (-9..=9).flat_map(move |y| {
                    (-9..=9).map(move |z| Vec3::new(x as f32, y as f32, z as f32))
                })
            });
            for point in grid.map(|p| p * 9.7) {
                let beam_meets = |reach: f32| {
                    (-4000..4000).any(|step| {
                        let at = point - light * step as f32 * 0.1;
                        view.iter()
                            .all(|&plane| Vec4::from_array(plane).dot(at.extend(1.0)) >= -reach)
                    })
                };
                if beam_meets(0.0) {
                    assert!(inside(&beams, point), "{point} is in a beam");
                    in_beams += 1;
                } else if inside(&beams, point) {
                    // Only what the steps along the beam just missed.
                    assert!(beam_meets(0.2), "{point} is beside the beams");
                    close += 1;
                }
            }
            assert!(in_beams > 100 && close < in_beams / 20);
        }
    }

    #[test]
    fn a_margin_takes_in_beams_beside_the_view() {
        let view = Camera::planes_from_view_projection(perspective(1.2, 1.0, 0.05, 60.0));
        // Straight behind the eye, lit from the side.
        let behind = Vec3::new(5.0, 0.0, 3.0);
        assert!(!inside(&beams(&view, Vec3::X, 0.0), behind));
        assert!(inside(&beams(&view, Vec3::X, 4.0), behind));
    }
}
