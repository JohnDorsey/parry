use crate::bounding_volume::Aabb;
use crate::math::{IVector, Pose, Real, Vector};
use crate::query::details::{
    CanonicalVoxelShape, VoxelsShapeContactManifoldsWorkspace, VoxelsShapeSubDetector,
};
use crate::query::{
    ContactManifold, ContactManifoldsWorkspace, PersistentQueryDispatcher, PointQuery,
    TypedWorkspaceData, WorkspaceData,
};
use crate::shape::{CompositeShape, Cuboid, Shape, SupportMap, VoxelType, Voxels};
use crate::utils::hashmap::{Entry, HashMap};
use crate::utils::PoseOpt;
use alloc::{boxed::Box, vec, vec::Vec};

impl WorkspaceData for VoxelsShapeContactManifoldsWorkspace<3> {
    fn as_typed_workspace_data(&self) -> TypedWorkspaceData<'_> {
        TypedWorkspaceData::VoxelsCompositeShapeContactManifoldsWorkspace(self)
    }

    fn clone_dyn(&self) -> Box<dyn WorkspaceData> {
        Box::new(self.clone())
    }
}

/// How much farther from a voxel a leaf is looked for than the voxel's own size and `prediction` (see [`LeavesTried::Near`]): over the `0.01` that a point may be outside the voxel
/// and still be kept, and the rounding.
const NEAR_SLACK: Real = 0.02;

/// Computes the contact manifold between voxels and a composite shape, both represented as a `Shape` trait-object.
pub fn contact_manifolds_voxels_composite_shape_shapes<ManifoldData, ContactData>(
    dispatcher: &dyn PersistentQueryDispatcher<ManifoldData, ContactData>,
    pos12: &Pose,
    shape1: &dyn Shape,
    shape2: &dyn Shape,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
    workspace: &mut Option<ContactManifoldsWorkspace>,
) where
    ManifoldData: Default + Clone,
    ContactData: Default + Copy,
{
    if let (Some(voxels1), Some(shape2)) = (shape1.as_voxels(), shape2.as_composite_shape()) {
        contact_manifolds_voxels_composite_shape(
            dispatcher, pos12, voxels1, shape2, prediction, manifolds, workspace, false,
        );
    } else if let (Some(shape1), Some(voxels2)) = (shape1.as_composite_shape(), shape2.as_voxels())
    {
        contact_manifolds_voxels_composite_shape(
            dispatcher,
            &pos12.inverse(),
            voxels2,
            shape1,
            prediction,
            manifolds,
            workspace,
            true,
        );
    }
}

/// Which leaves of the composite shape are tried against a voxel.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum LeavesTried {
    /// Those that touch the voxel's canonical shape's box, as before, and are within a voxel's size and `prediction` of the voxel itself. A point is kept only if it is on the voxel
    /// (see the filter below), and a solver of bodies that move less than a voxel's size in a step (the ones this is for) takes no point that is farther than that from its other
    /// shape, so a leaf that is not that near makes nothing that the solver can take, and tried all the same it makes a manifold with no point in it (**the same manifolds are made,
    /// in the same order, named for the same voxels and with the same points, for every manifold that has a point within that of its leaf**; the tests check it).
    Near,
    /// Every leaf that the voxel's canonical shape touches. The canonical shape of a voxel reaches through the solid (to the
    /// bounds of the composite shape's box) on each side that has another voxel against it, so a voxel of a large body
    /// that is deep in a composite shape is tried against every leaf in a large part of it. What was done before `Near`; kept
    /// to check it against (the tests do; nothing else makes it).
    #[cfg_attr(not(test), allow(dead_code))]
    Canonical,
}

/// Computes the contact manifold between voxels and a composite shape.
pub fn contact_manifolds_voxels_composite_shape<ManifoldData, ContactData>(
    dispatcher: &dyn PersistentQueryDispatcher<ManifoldData, ContactData>,
    pos12: &Pose,
    voxels1: &Voxels,
    shape2: &dyn CompositeShape,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
    workspace: &mut Option<ContactManifoldsWorkspace>,
    flipped: bool,
) where
    ManifoldData: Default + Clone,
    ContactData: Default + Copy,
{
    contact_manifolds_voxels_composite_shape_impl(
        dispatcher,
        pos12,
        voxels1,
        shape2,
        prediction,
        manifolds,
        workspace,
        flipped,
        LeavesTried::Near,
    );
}

pub(crate) fn contact_manifolds_voxels_composite_shape_impl<ManifoldData, ContactData>(
    dispatcher: &dyn PersistentQueryDispatcher<ManifoldData, ContactData>,
    pos12: &Pose,
    voxels1: &Voxels,
    shape2: &dyn CompositeShape,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
    workspace: &mut Option<ContactManifoldsWorkspace>,
    flipped: bool,
    leaves_tried: LeavesTried,
) where
    ManifoldData: Default + Clone,
    ContactData: Default + Copy,
{
    VoxelsShapeContactManifoldsWorkspace::<3>::ensure_exists(workspace);
    let workspace: &mut VoxelsShapeContactManifoldsWorkspace<3> =
        workspace.as_mut().unwrap().0.downcast_mut().unwrap();
    let new_timestamp = !workspace.timestamp;
    workspace.timestamp = new_timestamp;

    // TODO: avoid reallocating the new `manifolds` vec at each step.
    let mut old_manifolds = core::mem::take(manifolds);
    let bvh2 = shape2.bvh();
    let deformable = shape2.is_deformable();

    let radius1 = voxels1.voxel_size() / 2.0;
    let pos21 = pos12.inverse();

    let aabb1 = voxels1.local_aabb();
    let aabb2_1 = shape2.bvh().root_aabb().transform_by(pos12);
    let domain2_1 = Aabb {
        mins: aabb2_1.mins - radius1 * 10.0,
        maxs: aabb2_1.maxs + radius1 * 10.0,
    };

    // What the manifolds were, and in what order, before leaves were tried only where they are near (the solver takes the contacts of a pair in the order of its manifolds, and the
    // results of two orders are not the same to the bit): the manifold of a canonical shape and a leaf is where the first voxel with that canonical shape would have had it, in
    // order of voxel, and in the order of the tree among the leaves; and it is named for that voxel.
    let mut groups: HashMap<[u32; 2], (u32, u32)> = HashMap::default();
    let mut leaf_ranks: HashMap<u32, u32> = HashMap::default();
    // The place of each manifold in that order, in the order the manifolds are in now.
    let mut places: Vec<(u32, u32)> = Vec::new();

    if let Some(intersection_aabb1) = aabb1.intersection(&aabb2_1) {
        // (The voxels that are gone over are those in this range of the grid.)
        let [region_mins, region_maxs] =
            voxels1.voxel_range_intersecting_local_aabb(&intersection_aabb1);
        if leaves_tried == LeavesTried::Near {
            for vox1 in voxels1.voxels_intersecting_local_aabb(&intersection_aabb1) {
                let vox_type1 = vox1.state.voxel_type();
                if vox_type1 == VoxelType::Empty || vox_type1 == VoxelType::Interior {
                    continue;
                }
                let next = groups.len() as u32;
                let _ = groups
                    .entry(CanonicalVoxelShape::from_voxel(voxels1, &vox1).workspace_key)
                    .or_insert((next, vox1.linear_id.flat_id() as u32));
            }
            let root = bvh2.root_aabb();
            for (rank, leaf) in bvh2.intersect_aabb(&root).enumerate() {
                let _ = leaf_ranks.insert(leaf, rank as u32);
            }
        }

        for vox1 in voxels1.voxels_intersecting_local_aabb(&intersection_aabb1) {
            let vox_type1 = vox1.state.voxel_type();

            // TODO: would be nice to have a strategy to handle interior voxels for depenetration.
            if vox_type1 == VoxelType::Empty || vox_type1 == VoxelType::Interior {
                continue;
            }

            // A leaf is tried only if it is near the voxel itself (see `LeavesTried::Near`), as well as touching its canonical shape's box as before. A voxel of a body that is deep in
            // the composite shape, with the canonical shape that reaches through the solid, was tried against every leaf in a large part of it before, and made a manifold for each,
            // nearly all of them with no point. (A manifold that is made has its points, of every distance, and each is kept for the voxel it is on, as the voxels would have kept it:
            // below, where the points are asked which voxels they are on, and not the voxels which points they have.)
            let near_aabb2 = if leaves_tried == LeavesTried::Near {
                let reach = radius1 * 3.0 + Vector::splat(prediction + NEAR_SLACK);
                let aabb = Aabb::new(vox1.center - reach, vox1.center + reach).transform_by(&pos21);
                if bvh2.intersect_aabb(&aabb).next().is_none() {
                    continue;
                }
                Some(aabb)
            } else {
                None
            };

            // PERF: could we avoid repeated BVH traversals involving the same canonical shape?
            //       The issue is that we need to figure out what contact manifolds are associated
            //       to that canonical shape so we can update the included contact bitmask (and
            //       one way of figuring this out is to re-traverse the bvh).
            let canon1 = CanonicalVoxelShape::from_voxel(voxels1, &vox1);
            let group = groups.get(&canon1.workspace_key).copied().unwrap_or((0, 0));
            let (canonical_center1, canonical_shape1) = canon1.cuboid(voxels1, &vox1, domain2_1);
            let canonical_pose12 = Pose::from_translation(-canonical_center1) * pos12;

            let mut detect_hit = |leaf2: u32| {
                let key = [canon1.workspace_key[0], canon1.workspace_key[1], leaf2];

                // TODO: could we refactor the workspace system between Voxels, HeightField, and CompoundShape?
                //       (and maybe TriMesh too but it's using a different approach).
                let (sub_detector, manifold_updated) =
                    match workspace.sub_detectors.entry(key.into()) {
                        Entry::Occupied(entry) => {
                            let sub_detector = entry.into_mut();

                            if sub_detector.timestamp != new_timestamp {
                                let manifold = old_manifolds[sub_detector.manifold_id].take();
                                *sub_detector = VoxelsShapeSubDetector {
                                    manifold_id: manifolds.len(),
                                    timestamp: new_timestamp,
                                    selected_contacts: 0,
                                };

                                manifolds.push(manifold);
                                if leaves_tried == LeavesTried::Near {
                                    places.push((group.0, leaf_ranks[&leaf2]));
                                }
                                (sub_detector, false)
                            } else {
                                (sub_detector, true)
                            }
                        }
                        Entry::Vacant(entry) => {
                            let sub_detector = VoxelsShapeSubDetector {
                                manifold_id: manifolds.len(),
                                selected_contacts: 0,
                                timestamp: new_timestamp,
                            };

                            let vox_id = if leaves_tried == LeavesTried::Near {
                                group.1
                            } else {
                                vox1.linear_id.flat_id() as u32
                            };
                            let (id1, id2) = if flipped {
                                (leaf2, vox_id)
                            } else {
                                (vox_id, leaf2)
                            };
                            manifolds.push(ContactManifold::with_data(
                                id1,
                                id2,
                                ManifoldData::default(),
                            ));
                            if leaves_tried == LeavesTried::Near {
                                places.push((group.0, leaf_ranks[&leaf2]));
                            }

                            (entry.insert(sub_detector), false)
                        }
                    };

                /*
                 * Update the contact manifold if needed.
                 */
                let manifold = &mut manifolds[sub_detector.manifold_id];

                shape2.map_part_at(leaf2, &mut |part_pos2, part_shape2, _| {
                    let relative_pos12 = part_pos2.prepend_to(&canonical_pose12);

                    if !manifold_updated {
                        if deformable {
                            manifold.mark_shapes_deformed();
                        }

                        // If we already computed contacts in the previous simulation step, their
                        // local points are relative to the previously calculated canonical shape
                        // which might not have the same local center as the one computed in this
                        // step (because it’s based on the position of shape2 relative to voxels1).
                        // So we need to adjust the local points to account for the position difference
                        // and keep the point at the same "canonical-shape-space" location as in the previous frame.
                        let prev_center = if flipped {
                            manifold
                                .subshape_pos2()
                                .as_ref()
                                .map(|p| p.translation)
                                .unwrap_or_default()
                        } else {
                            manifold
                                .subshape_pos1()
                                .as_ref()
                                .map(|p| p.translation)
                                .unwrap_or_default()
                        };
                        let delta_center = canonical_center1 - prev_center;

                        if flipped {
                            for pt in &mut manifold.points {
                                pt.local_p2 -= delta_center;
                            }
                        } else {
                            for pt in &mut manifold.points {
                                pt.local_p1 -= delta_center;
                            }
                        }

                        // Update contacts.
                        if flipped {
                            manifold.set_subshape_pos1(part_pos2.copied());
                            manifold
                                .set_subshape_pos2(Some(Pose::from_translation(canonical_center1)));
                            let _ = dispatcher.contact_manifold_convex_convex(
                                &relative_pos12.inverse(),
                                part_shape2,
                                &canonical_shape1,
                                None,
                                None,
                                prediction,
                                manifold,
                            );
                        } else {
                            manifold
                                .set_subshape_pos1(Some(Pose::from_translation(canonical_center1)));
                            manifold.set_subshape_pos2(part_pos2.copied());
                            let _ = dispatcher.contact_manifold_convex_convex(
                                &relative_pos12,
                                &canonical_shape1,
                                part_shape2,
                                None,
                                None,
                                prediction,
                                manifold,
                            );
                        }
                    }

                    /*
                     * Filter-out points that don’t belong to this block.
                     */
                    let test_voxel = Cuboid::new(radius1 + Vector::splat(1.0e-2));
                    let penetration_dir1 = if flipped {
                        manifold.local_n2
                    } else {
                        manifold.local_n1
                    };

                    if leaves_tried == LeavesTried::Near {
                        // The voxels that have the canonical shape of this manifold, and that the points are on, are not only the ones that were near the leaf and made the manifold:
                        // the points of a face that are farther from a leaf that is turned against it are on the voxels along the face. So the points are asked for the voxels they are in
                        // (once, by the voxel that made the manifold), and not the voxels for the points, which is what the voxels that are all gone over do below.
                        if !manifold_updated {
                            let widen = Vector::splat(2.0 * NEAR_SLACK);
                            for (i, pt) in manifold.points.iter().enumerate() {
                                let place = if flipped {
                                    manifold.subshape_pos2().transform_point(pt.local_p2)
                                } else {
                                    manifold.subshape_pos1().transform_point(pt.local_p1)
                                };
                                let low = voxels1.voxel_at_point(place - widen).max(region_mins);
                                let high = (voxels1.voxel_at_point(place + widen) + IVector::ONE)
                                    .min(region_maxs);
                                for other in voxels1.voxels_in_range(low, high) {
                                    let other_type = other.state.voxel_type();
                                    if other_type == VoxelType::Empty
                                        || other_type == VoxelType::Interior
                                        || CanonicalVoxelShape::from_voxel(voxels1, &other)
                                            .workspace_key
                                            != canon1.workspace_key
                                    {
                                        continue;
                                    }
                                    if pt.dist < 0.0 {
                                        let cuboid1 = Cuboid::new(radius1);
                                        let sp1 = cuboid1.local_support_point(-penetration_dir1)
                                            + other.center;
                                        let sm2 = part_shape2
                                            .as_support_map()
                                            .expect("Unsupported collision pair.");
                                        let sp2 = sm2
                                            .support_point(&relative_pos12, penetration_dir1)
                                            + canonical_center1;
                                        let test_dist = (sp2 - sp1).dot(-penetration_dir1);
                                        if test_dist >= pt.dist {
                                            continue;
                                        }
                                    }
                                    sub_detector.selected_contacts |= (test_voxel
                                        .contains_local_point(place - other.center)
                                        as u32)
                                        << i;
                                }
                            }
                        }
                    } else {
                        for (i, pt) in manifold.points.iter().enumerate() {
                            if pt.dist < 0.0 {
                                // If this is a penetration, double-check that we are not hitting the
                                // interior of the infinitely expanded canonical shape by checking if
                                // the opposite normal had led to a better vector.
                                let cuboid1 = Cuboid::new(radius1);
                                let sp1 =
                                    cuboid1.local_support_point(-penetration_dir1) + vox1.center;
                                let sm2 = part_shape2
                                    .as_support_map()
                                    .expect("Unsupported collision pair.");
                                let sp2 = sm2.support_point(&relative_pos12, penetration_dir1)
                                    + canonical_center1;
                                let test_dist = (sp2 - sp1).dot(-penetration_dir1);
                                let keep = test_dist < pt.dist;

                                if !keep {
                                    // We don’t want to keep this point as it is an incorrect penetration
                                    // caused by the canonical shape expansion.
                                    continue;
                                }
                            }

                            let pt_in_voxel_space = if flipped {
                                manifold.subshape_pos2().transform_point(pt.local_p2) - vox1.center
                            } else {
                                manifold.subshape_pos1().transform_point(pt.local_p1) - vox1.center
                            };
                            sub_detector.selected_contacts |=
                                (test_voxel.contains_local_point(pt_in_voxel_space) as u32) << i;
                        }
                    }
                });
            };

            let canon_aabb1_2 = canonical_shape1.compute_aabb(&canonical_pose12.inverse());
            // (A leaf that touches each of two boxes of the axes touches the box that is where they overlap, so this is the leaves that touch both.)
            let wanted = match &near_aabb2 {
                Some(near) => canon_aabb1_2.intersection(near),
                None => Some(canon_aabb1_2),
            };
            if let Some(wanted) = wanted {
                for leaf_id in bvh2.intersect_aabb(&wanted) {
                    detect_hit(leaf_id);
                }
            }
        }
    }

    // The manifolds in the order they were in.
    if leaves_tried == LeavesTried::Near && places.windows(2).any(|pair| pair[0] > pair[1]) {
        let mut order: Vec<usize> = (0..manifolds.len()).collect();
        order.sort_by_key(|&index| places[index]);
        let mut now_at = vec![0; order.len()];
        for (new, &old) in order.iter().enumerate() {
            now_at[old] = new;
        }
        let mut slots: Vec<Option<_>> = manifolds.drain(..).map(Some).collect();
        for &old in &order {
            manifolds.extend(slots[old].take());
        }
        for sub_detector in workspace.sub_detectors.values_mut() {
            if sub_detector.timestamp == new_timestamp {
                sub_detector.manifold_id = now_at[sub_detector.manifold_id];
            }
        }
    }

    // Remove contacts marked as ignored.
    for sub_detector in workspace.sub_detectors.values() {
        if sub_detector.timestamp == new_timestamp {
            let manifold = &mut manifolds[sub_detector.manifold_id];
            let mut k = 0;
            manifold.points.retain(|_| {
                let keep = (sub_detector.selected_contacts & (1 << k)) != 0;
                k += 1;
                keep
            });
        }
    }

    // Remove detectors which no longer index a valid manifold.
    workspace
        .sub_detectors
        .retain(|_, detector| detector.timestamp == new_timestamp);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{IVector, Rotation};
    use crate::query::DefaultQueryDispatcher;
    use crate::shape::{Compound, SharedShape};
    use alloc::{format, string::String};
    use oorandom::Rand32;

    type Manifold = ContactManifold<(), ()>;

    fn between(random: &mut Rand32, least: f32, most: f32) -> Real {
        (least + (most - least) * random.rand_float()) as Real
    }

    /// A body of voxels as big as `size`, with random holes that leave most of it, so that it has inside voxels and some with a free face.
    fn body(random: &mut Rand32, size: [i64; 3]) -> Voxels {
        let mut coordinates = Vec::new();
        for x in 0..size[0] {
            for y in 0..size[1] {
                for z in 0..size[2] {
                    if random.rand_float() < 0.9 {
                        coordinates.push(IVector::new(x as _, y as _, z as _));
                    }
                }
            }
        }
        Voxels::new(Vector::new(1.0, 1.0, 1.0), &coordinates)
    }

    /// Boxes in a region around a body of `size` voxels, some turned: as many as a brick of terrain with a hole in it has.
    fn boxes(random: &mut Rand32, size: [i64; 3], count: u32, turned: f32) -> Compound {
        let mut shapes = Vec::new();
        for _ in 0..count {
            let centre = Vector::new(
                between(random, -3.0, size[0] as f32 + 3.0),
                between(random, -3.0, size[1] as f32 + 3.0),
                between(random, -3.0, size[2] as f32 + 3.0),
            );
            let half = (
                between(random, 0.3, 2.5),
                between(random, 0.3, 2.5),
                between(random, 0.3, 2.5),
            );
            let turn = if random.rand_float() < turned {
                Rotation::from_axis_angle(
                    Vector::new(between(random, -1.0, 1.0), between(random, -1.0, 1.0), 1.0)
                        .normalize(),
                    between(random, 0.0, 3.0),
                )
            } else {
                Rotation::IDENTITY
            };
            shapes.push((
                Pose::from_parts(centre, turn),
                SharedShape::cuboid(half.0, half.1, half.2),
            ));
        }
        Compound::new(shapes)
    }

    /// What a step made of the contacts, in a form that is the same when they are: each manifold that has a point no farther than `reach`, in the order the manifolds are in,
    /// with the voxel and the leaf it is named for and all its points (the other manifolds are not compared: see `compare`).
    fn contacts_of(manifolds: &[Manifold], reach: Real) -> Vec<(u32, u32, Vec<String>)> {
        manifolds
            .iter()
            .filter(|manifold| manifold.points.iter().any(|point| point.dist <= reach))
            .map(|manifold| {
                (
                    manifold.subshape1,
                    manifold.subshape2,
                    manifold
                        .points
                        .iter()
                        .map(|point| {
                            format!(
                                "{:?} {:?} {:?} {:?} {:?}",
                                point.local_p1, point.local_p2, point.dist, point.fid1, point.fid2
                            )
                        })
                        .collect(),
                )
            })
            .collect()
    }

    struct Run {
        manifolds: Vec<Manifold>,
        workspace: Option<ContactManifoldsWorkspace>,
    }

    impl Run {
        fn new() -> Self {
            Self {
                manifolds: Vec::new(),
                workspace: None,
            }
        }

        fn step(
            &mut self,
            tried: LeavesTried,
            pose: &Pose,
            voxels: &Voxels,
            boxes: &Compound,
            prediction: Real,
            flipped: bool,
        ) {
            contact_manifolds_voxels_composite_shape_impl(
                &DefaultQueryDispatcher,
                pose,
                voxels,
                boxes,
                prediction,
                &mut self.manifolds,
                &mut self.workspace,
                flipped,
                tried,
            );
        }
    }

    /// Makes steps of bodies of voxels in boxes, `turned` being how many of the boxes are turned, and checks that the leaves tried only where they are near the voxel make the
    /// manifolds that every leaf the canonical shape touches does, to the bit and in the same order, for those that have a point within a voxel's size and the prediction distance
    /// of their leaf: in the first step and in the steps after it (which keep the manifolds that are there), with the voxels first or second. Returns the number of manifolds
    /// that were checked, and the number of manifolds there were with every leaf and with only the near ones.
    fn compare(turned: f32) -> (usize, usize, usize) {
        let (mut manifolds_with_every_leaf, mut manifolds_with_the_near_ones, mut checked) =
            (0, 0, 0);
        for seed in 0..80 {
            let mut random = Rand32::new(seed);
            let size = [
                4 + i64::from(random.rand_range(0..6)),
                3 + i64::from(random.rand_range(0..4)),
                4 + i64::from(random.rand_range(0..6)),
            ];
            let voxels = body(&mut random, size);
            let count = 10 + random.rand_range(0..60);
            let boxes = boxes(&mut random, size, count, turned);
            let prediction = between(&mut random, 0.02, 0.2);
            let flipped = seed % 2 == 1;
            let mut every = Run::new();
            let mut near = Run::new();
            let mut translation = Vector::new(
                between(&mut random, -1.0, 1.0),
                between(&mut random, -1.0, 1.0),
                between(&mut random, -1.0, 1.0),
            );
            let mut turn = if seed % 3 == 0 {
                Rotation::IDENTITY
            } else {
                Rotation::from_axis_angle(
                    Vector::new(0.3, 1.0, 0.2).normalize(),
                    between(&mut random, 0.0, 3.0),
                )
            };
            for step in 0..4 {
                let pose = Pose::from_parts(translation, turn);
                every.step(
                    LeavesTried::Canonical,
                    &pose,
                    &voxels,
                    &boxes,
                    prediction,
                    flipped,
                );
                near.step(
                    LeavesTried::Near,
                    &pose,
                    &voxels,
                    &boxes,
                    prediction,
                    flipped,
                );
                // (A manifold of the old way with no point so near its leaf is of a canonical shape that no voxel near the leaf has: it is not made now, and is left out of both. Its
                // points are all farther than a voxel from the leaf, so the solver of a body that moves less than a voxel in a step takes none of them.)
                let reach = prediction + 1.0 + NEAR_SLACK;
                let found_near = contacts_of(&near.manifolds, reach);
                let found_every = contacts_of(&every.manifolds, reach);
                if found_near != found_every {
                    let first = (0..found_near.len().max(found_every.len()))
                        .find(|&i| found_near.get(i) != found_every.get(i))
                        .unwrap();
                    panic!(
                        "seed {seed}, step {step}, flipped {flipped}: {} manifolds with the near leaves, {} with every leaf; the first difference, at {first}: near {:?}, every {:?}",
                        found_near.len(),
                        found_every.len(),
                        found_near.get(first),
                        found_every.get(first)
                    );
                }
                manifolds_with_every_leaf += every.manifolds.len();
                manifolds_with_the_near_ones += near.manifolds.len();
                checked += found_near.len();
                translation += Vector::new(
                    between(&mut random, -0.05, 0.05),
                    between(&mut random, -0.05, 0.05),
                    between(&mut random, -0.05, 0.05),
                );
                turn = Rotation::from_axis_angle(
                    Vector::new(0.1, 1.0, 0.3).normalize(),
                    between(&mut random, -0.03, 0.03),
                ) * turn;
            }
        }
        (
            checked,
            manifolds_with_every_leaf,
            manifolds_with_the_near_ones,
        )
    }

    /// For boxes that are not turned (those of terrain), the leaves tried only where they are near make the manifolds that every leaf that the canonical shape touches does.
    #[test]
    fn near_leaves_make_the_contacts_of_every_leaf_against_boxes_that_are_not_turned() {
        let (checked, every, near) = compare(0.0);
        // (The test is of something if there were contacts, and if there were manifolds with none to leave out.)
        assert!(checked > 200, "{checked} manifolds with points");
        assert!(near * 2 < every, "{near} against {every}");
    }

    /// The same for boxes that are turned, half of them.
    #[test]
    fn near_leaves_make_the_contacts_of_every_leaf_against_boxes_that_are_turned() {
        let (checked, every, near) = compare(0.5);
        assert!(checked > 100, "{checked} manifolds with points");
        assert!(near * 2 < every, "{near} against {every}");
    }

    /// A body that is deep in a composite shape makes manifolds for the leaves at its surface, not for every leaf that its inside is in.
    #[test]
    fn a_body_deep_in_boxes_makes_manifolds_only_where_it_touches() {
        let voxels = Voxels::new(
            Vector::new(1.0, 1.0, 1.0),
            &(0..20)
                .flat_map(|x| (0..6).flat_map(move |y| (0..20).map(move |z| IVector::new(x, y, z))))
                .collect::<Vec<_>>(),
        );
        // A slab of boxes that the body is in, a metre of each box beyond its surface: every box is under the body's top and around its sides.
        let mut shapes = Vec::new();
        for x in 0..10 {
            for z in 0..10 {
                for y in 0..3 {
                    shapes.push((
                        Pose::from_parts(
                            Vector::new(
                                x as Real * 2.0 + 1.0,
                                y as Real * 2.0 + 1.0,
                                z as Real * 2.0 + 1.0,
                            ),
                            Rotation::IDENTITY,
                        ),
                        SharedShape::cuboid(1.0, 1.0, 1.0),
                    ));
                }
            }
        }
        let boxes = Compound::new(shapes);
        let mut run = Run::new();
        run.step(
            LeavesTried::Near,
            &Pose::from_parts(Vector::new(0.5, 0.0, 0.5), Rotation::IDENTITY),
            &voxels,
            &boxes,
            0.1,
            false,
        );
        let mut every = Run::new();
        every.step(
            LeavesTried::Canonical,
            &Pose::from_parts(Vector::new(0.5, 0.0, 0.5), Rotation::IDENTITY),
            &voxels,
            &boxes,
            0.1,
            false,
        );
        assert_eq!(
            contacts_of(&run.manifolds, 1.2),
            contacts_of(&every.manifolds, 1.2)
        );
        // (Of 600 voxels of the surface and 300 boxes there are some thousands of pairs that overlap.)
        assert!(
            every.manifolds.len() > 5 * run.manifolds.len(),
            "{} against {}",
            run.manifolds.len(),
            every.manifolds.len()
        );
    }
}
