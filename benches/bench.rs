use criterion::{Criterion, criterion_group, criterion_main};
#[cfg(feature = "parry")]
use parry3d_f64::{
    math::{Pose, Vector},
    query::{PointQuery, QueryDispatcher, Ray, RayCast},
    shape::{Ball, HalfSpace},
};

#[cfg(feature = "parry")]
use planetmap::parry::{FlatTerrain, Planet, PlanetDispatcher};
use planetmap::{CacheManager, Chunk, cache::Config, cubemap};

#[cfg(feature = "parry")]
criterion_group!(benches, cache, face_coords, samples, collision);
#[cfg(not(feature = "parry"))]
criterion_group!(benches, cache, face_coords, samples);
criterion_main!(benches);

// Criterion's callbacks cannot return a Result. Fail the benchmark process
// with the operation's error rather than measure a silently failed query.
fn benchmark_result<T, E: std::fmt::Debug>(result: Result<T, E>, operation: &str) -> T {
    match result {
        Ok(value) => value,
        Err(error) => {
            eprintln!("{operation}: {error:?}");
            std::process::exit(1);
        }
    }
}

fn face_coords(c: &mut Criterion) {
    c.bench_function("get vector coordinates on face", |b| {
        b.iter(|| {
            let v = na::Vector3::new(0.42, 0.17, 0.12);
            std::hint::black_box(cubemap::Face::coords(&v));
        });
    });
}

fn cache(c: &mut Criterion) {
    let mut mgr = benchmark_result(
        CacheManager::new(2048, Config::default()),
        "create benchmark cache",
    );
    let mut transfers = Vec::with_capacity(2048);
    mgr.update(
        planetmap::cache::viewpoint_refinement(&[na::Point3::from(na::Vector3::z())]),
        &mut transfers,
        None,
        |_, _| {},
    );
    resolve_transfers(&mut mgr, &transfers);
    c.bench_function("best-case update", move |b| {
        let mut transfers = Vec::with_capacity(2048);
        b.iter(|| {
            mgr.update(
                planetmap::cache::viewpoint_refinement(&[na::Point3::from(na::Vector3::z())]),
                &mut transfers,
                None,
                |_, _| {},
            );
        });
    });

    let mut mgr = benchmark_result(
        CacheManager::new(2048, Config::default()),
        "create benchmark cache",
    );
    mgr.update(
        planetmap::cache::viewpoint_refinement(&[na::Point3::from(na::Vector3::z())]),
        &mut transfers,
        None,
        |_, _| {},
    );
    resolve_transfers(&mut mgr, &transfers);
    let diagonal1 = na::Point3::from(-na::Vector3::new(1.0, 1.0, 1.0).normalize());
    let diagonal2 = na::Point3::from(na::Vector3::new(1.0, 1.0, 1.0).normalize());
    c.bench_function("worst-case update", move |b| {
        let mut which = true;
        b.iter(|| {
            if which {
                mgr.update(
                    planetmap::cache::viewpoint_refinement(&[diagonal1]),
                    &mut transfers,
                    None,
                    |_, _| {},
                );
            } else {
                mgr.update(
                    planetmap::cache::viewpoint_refinement(&[diagonal2]),
                    &mut transfers,
                    None,
                    |_, _| {},
                );
            }
            resolve_transfers(&mut mgr, &transfers);
            which = !which;
        });
    });
}

fn resolve_transfers(mgr: &mut CacheManager, transfers: &[Chunk]) {
    for &transfer in transfers {
        let slot = benchmark_result(
            mgr.allocate(transfer).ok_or("no available slot"),
            "allocate benchmark transfer",
        );
        benchmark_result(mgr.release(slot), "release benchmark transfer");
    }
}

#[cfg(feature = "parry")]
fn collision(c: &mut Criterion) {
    let planet = benchmark_planet(32, PLANET_RADIUS);
    collision_local(c, &planet);
    collision_proximity(c, &planet);
    collision_pair(c, &planet);
    collision_raycast(c, &planet);
}

#[cfg(feature = "parry")]
const PLANET_RADIUS: f64 = 6_371_000.0;

#[cfg(feature = "parry")]
fn benchmark_planet(capacity: u32, radius: f64) -> Planet {
    let terrain = benchmark_result(
        FlatTerrain::new(2u32.pow(12), 17),
        "create benchmark terrain",
    );
    benchmark_result(
        Planet::new(std::sync::Arc::new(terrain), capacity, radius),
        "create benchmark planet",
    )
}

#[cfg(feature = "parry")]
fn collision_local(c: &mut Criterion, planet: &Planet) {
    let ball = Ball { radius: 1.0 };

    c.bench_function("intersect", |b| {
        b.iter(|| {
            assert!(
                benchmark_result(
                    PlanetDispatcher.intersection_test(
                        &Pose::translation(PLANET_RADIUS, 0.0, 0.0),
                        planet,
                        &ball
                    ),
                    "intersection test"
                )
                .intersecting
            );
        });
    });

    c.bench_function("collision broadphase near seam", |b| {
        use parry3d_f64::bounding_volume::Aabb;
        let center = Vector::new(0.0, PLANET_RADIUS + 0.1, 0.0);
        let aabb = Aabb::from_half_extents(center, Vector::splat(1.0));
        let sphere = aabb.bounding_sphere();
        b.iter(|| {
            let mut count = 0;
            planet.map_elements_in_local_sphere(&sphere, &aabb, |_| {
                count += 1;
                true
            });
            std::hint::black_box(count)
        });
    });

    // Alternating opposite faces with a one-slot cache measures the cost
    // of sampling/building new collision chunks, not only warm traversal.
    let churn = benchmark_planet(1, PLANET_RADIUS);
    let churn_boxes = [
        parry3d_f64::bounding_volume::Aabb::from_half_extents(
            Vector::new(PLANET_RADIUS + 0.1, 1.0, 1.0),
            Vector::splat(1.0),
        ),
        parry3d_f64::bounding_volume::Aabb::from_half_extents(
            Vector::new(-PLANET_RADIUS - 0.1, 1.0, 1.0),
            Vector::splat(1.0),
        ),
    ];
    let churn_spheres = churn_boxes.map(|aabb| aabb.bounding_sphere());
    let mut next_face = 0;
    c.bench_function("collision broadphase cache churn", |b| {
        b.iter(|| {
            let index = next_face;
            next_face ^= 1;
            let mut count = 0;
            churn.map_elements_in_local_sphere(&churn_spheres[index], &churn_boxes[index], |_| {
                count += 1;
                true
            });
            std::hint::black_box(count)
        });
    });
}

#[cfg(feature = "parry")]
fn collision_proximity(c: &mut Criterion, planet: &Planet) {
    let ball = Ball { radius: 1.0 };
    // Shape-to-planet minimum-separation queries cover the full cubemap
    // hierarchy rather than only the collision AABB's current chunk.
    let proximity_pose = Pose::translation(PLANET_RADIUS + 2.5, 0.2, -0.4);
    c.bench_function("planet distance ball", |b| {
        b.iter(|| {
            std::hint::black_box(benchmark_result(
                PlanetDispatcher.distance(&proximity_pose, planet, &ball),
                "distance query",
            ))
        });
    });
    c.bench_function("planet closest points ball", |b| {
        b.iter(|| {
            std::hint::black_box(benchmark_result(
                PlanetDispatcher.closest_points(&proximity_pose, planet, &ball, 10.0),
                "closest_points query",
            ))
        });
    });
    c.bench_function("planet contact ball", |b| {
        b.iter(|| {
            std::hint::black_box(benchmark_result(
                PlanetDispatcher.contact(&proximity_pose, planet, &ball, 3.0),
                "contact query",
            ))
        });
    });
}

#[cfg(feature = "parry")]
fn collision_pair(c: &mut Criterion, planet: &Planet) {
    // Dual cubemap branch-and-bound over both independently streamed
    // planetary triangle meshes, without materializing either full mesh.
    let moon = benchmark_planet(32, 500_000.0);
    let moon_pose = Pose::translation(PLANET_RADIUS + 500_000.0 + 2.5, 0.0, 0.0);
    c.bench_function("planet pair distance near axis", |b| {
        b.iter(|| {
            std::hint::black_box(benchmark_result(
                PlanetDispatcher.distance(&moon_pose, planet, &moon),
                "distance query",
            ))
        });
    });
    c.bench_function("planet pair closest points near axis", |b| {
        b.iter(|| {
            std::hint::black_box(benchmark_result(
                PlanetDispatcher.closest_points(&moon_pose, planet, &moon, 10.0),
                "closest_points query",
            ))
        });
    });
    c.bench_function("planet pair contact near axis", |b| {
        b.iter(|| {
            std::hint::black_box(benchmark_result(
                PlanetDispatcher.contact(&moon_pose, planet, &moon, 3.0),
                "contact query",
            ))
        });
    });
    let distant_moon_pose = Pose::translation(9_000_000.0, 0.0, 0.0);
    c.bench_function("planet pair distance far separated", |b| {
        b.iter(|| {
            std::hint::black_box(benchmark_result(
                PlanetDispatcher.distance(&distant_moon_pose, planet, &moon),
                "distance query",
            ))
        });
    });
    // Infinite supporting planes have no finite bounding sphere; the
    // directional region hierarchy must prune globally without scanning
    // every tile on the 4096x4096 cubemap face.
    let halfspace = HalfSpace::new(Vector::X);
    let plane_pose = Pose::translation(-PLANET_RADIUS - 2.5, 0.0, 0.0);
    c.bench_function("planet distance halfspace", |b| {
        b.iter(|| {
            std::hint::black_box(benchmark_result(
                PlanetDispatcher.distance(&plane_pose, planet, &halfspace),
                "distance query",
            ))
        });
    });
}

#[cfg(feature = "parry")]
fn collision_raycast(c: &mut Criterion, planet: &Planet) {
    c.bench_function("short raycast", |b| {
        b.iter(|| {
            planet.cast_local_ray(
                &Ray {
                    origin: Vector::new(PLANET_RADIUS + 1.0, 0.0, 0.0),
                    dir: Vector::Y,
                },
                1e1,
                true,
            );
        });
    });

    c.bench_function("long raycast", |b| {
        b.iter(|| {
            planet.cast_local_ray(
                &Ray {
                    origin: Vector::new(PLANET_RADIUS + 1.0, 0.0, 0.0),
                    dir: Vector::Y,
                },
                1e3,
                true,
            );
        });
    });

    c.bench_function("hit raycast", |b| {
        let ray = Ray {
            origin: Vector::new(PLANET_RADIUS + 10.0, 1.0, 1.0),
            dir: -Vector::X,
        };
        b.iter(|| planet.cast_local_ray(&ray, 100.0, true));
    });

    // A confirmed regression case at the intersection of three cube faces.
    // The original origin-directed quad walk missed this existing triangle.
    c.bench_function("corner seam raycast", |b| {
        let ray = Ray {
            origin: Vector::new(
                3_678_337.188_936_222,
                3_678_238.609_673_481_4,
                -3_678_337.188_739_006_4,
            ),
            dir: Vector::new(
                -0.577_355_426_853_248_6,
                -0.577_339_953_755_108,
                0.577_355_426_822_293_5,
            ),
        };
        b.iter(|| planet.cast_local_ray(&ray, 20.0, true));
    });

    // Containment is used by contact and signed-distance queries; measure
    // exact near-surface classification separately from guaranteed-core hits.
    let near_inside = Vector::new(PLANET_RADIUS - 1.0, 0.5, 0.5);
    let near_outside = Vector::new(PLANET_RADIUS + 1.0, 0.5, 0.5);
    let core = Vector::new(PLANET_RADIUS * 0.5, 0.0, 0.0);
    c.bench_function("point contains near inside", |b| {
        b.iter(|| planet.contains_local_point(near_inside));
    });
    c.bench_function("point contains near outside", |b| {
        b.iter(|| planet.contains_local_point(near_outside));
    });
    c.bench_function("point contains core", |b| {
        b.iter(|| planet.contains_local_point(core));
    });
    c.bench_function("point solid near inside", |b| {
        b.iter(|| planet.project_local_point(near_inside, true));
    });
    c.bench_function("point hollow near inside", |b| {
        b.iter(|| planet.project_local_point(near_inside, false));
    });
    c.bench_function("point solid near outside", |b| {
        b.iter(|| planet.project_local_point(near_outside, true));
    });

    c.bench_function("project point", |b| {
        b.iter(|| {
            planet.project_point(
                &Pose::identity(),
                Vector::new(PLANET_RADIUS + 1.0, 0.0, 0.0),
                true,
            )
        });
    });
}

#[cfg(feature = "fearless_simd")]
fn sample_batch<S: fearless_simd::Simd>(simd: S, coords: cubemap::Coords, side: u32) {
    for directions in coords.samples_ps(simd, side) {
        std::hint::black_box(directions);
    }
}

#[cfg(feature = "fearless_simd")]
fn samples(c: &mut Criterion) {
    use criterion::{BenchmarkId, Throughput};
    use fearless_simd::{Level, dispatch};
    let mut group = c.benchmark_group("direction samples");
    let level = Level::new();
    for (face, side) in [(64u32, 17u32), (4096, 65), (1 << 31, 17), (u32::MAX, 129)] {
        let coords = benchmark_result(
            cubemap::Coords::new(face, cubemap::Face::Py, face / 2, face / 3)
                .ok_or("invalid coordinates"),
            "create sample coordinates",
        );
        group.throughput(Throughput::Elements(u64::from(side).pow(2)));
        let id = format!("{face}/{side}");
        group.bench_function(BenchmarkId::new("scalar f32", &id), |b| {
            b.iter(|| {
                for direction in std::hint::black_box(coords).samples::<f32>(side) {
                    std::hint::black_box(direction);
                }
            });
        });
        group.bench_function(BenchmarkId::new("native SIMD", &id), |b| {
            b.iter(
                || dispatch!(level, simd => sample_batch(simd, std::hint::black_box(coords), side)),
            );
        });
    }
    group.finish();
}
#[cfg(not(feature = "fearless_simd"))]
fn samples(_: &mut Criterion) {}
