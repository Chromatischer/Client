//! What can cast a shadow into the camera's view: the view's frustum swept
//! toward the light. Iris's `AdvancedShadowCullingFrustum` leaves out of a
//! pack's shadow pass whatever lies outside the same shape.

use glam::{Vec3, Vec4};

/// The most planes [`planes`] returns: those of the frustum that stay, `k`,
/// and one for each pair with one of the `6 - k` that don't.
pub const MAX_PLANES: usize = 12;

/// What a shadow view draws: the faces turned `toward` the light, of the
/// sections inside `planes`, normals inward and relative to the eye.
pub struct Casters {
    pub toward: Vec3,
    pub planes: Vec<[f32; 4]>,
}

/// The planes around every point from which something can cast a shadow into
/// the frustum of `view`'s planes, normals inward, with the light in the
/// direction `light`. `view`'s planes are moved out by `margin` blocks first.
pub fn planes(view: &[[f32; 4]; 6], light: Vec3, margin: f32) -> Vec<[f32; 4]> {
    let view = view.map(|plane| Vec4::from_array(plane) + Vec4::W * margin);
    // A caster is a point of the frustum moved some way toward the light, so
    // each plane bounds the casters if that way leads further inside it. The
    // others bound them only in the combinations moving that way leaves
    // alone (Fourier-Motzkin elimination of the distance moved).
    let (stay, go): (Vec<Vec4>, Vec<Vec4>) = view
        .into_iter()
        .partition(|plane| plane.truncate().dot(light) >= 0.0);
    let pairs = stay.iter().flat_map(|&a| {
        go.iter().filter_map(move |&b| {
            let plane = a * -b.truncate().dot(light) + b * a.truncate().dot(light);
            let length = plane.truncate().length();
            // Two opposite planes leave nothing to bound.
            (length > 1e-6).then(|| plane / length)
        })
    });
    let planes: Vec<_> = pairs
        .chain(stay.iter().copied())
        .map(|plane| plane.to_array())
        .collect();
    debug_assert!(planes.len() <= MAX_PLANES);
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

    /// Points on a grid around the eye are inside the casters' planes just if
    /// going away from the light from there meets the view.
    #[test]
    fn a_point_is_a_caster_if_its_shadow_meets_the_view() {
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
            let casters = planes(&view, light, 0.0);
            let (mut in_casters, mut close) = (0, 0);
            let grid = (-9..=9).flat_map(|x| {
                (-9..=9).flat_map(move |y| {
                    (-9..=9).map(move |z| Vec3::new(x as f32, y as f32, z as f32))
                })
            });
            for point in grid.map(|p| p * 9.7) {
                let shadow_meets = |reach: f32| {
                    (0..4000).any(|step| {
                        let at = point - light * step as f32 * 0.1;
                        view.iter()
                            .all(|&plane| Vec4::from_array(plane).dot(at.extend(1.0)) >= -reach)
                    })
                };
                if shadow_meets(0.0) {
                    assert!(inside(&casters, point), "{point} casts into the view");
                    in_casters += 1;
                } else if inside(&casters, point) {
                    // Only what the steps along the shadow just missed.
                    assert!(shadow_meets(0.2), "{point} casts past the view");
                    close += 1;
                }
            }
            assert!(in_casters > 100 && close < in_casters / 20);
        }
    }

    #[test]
    fn a_margin_takes_in_casters_beside_the_view() {
        let view = Camera::planes_from_view_projection(perspective(1.2, 1.0, 0.05, 60.0));
        // Straight behind the eye, lit from the side.
        let behind = Vec3::new(5.0, 0.0, 3.0);
        assert!(!inside(&planes(&view, Vec3::X, 0.0), behind));
        assert!(inside(&planes(&view, Vec3::X, 4.0), behind));
    }
}
