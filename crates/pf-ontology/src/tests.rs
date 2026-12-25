use crate::graph::{Csr, Graph};
use crate::obo::Obo;
use crate::sparse::{SparseView, information_accretion, map_max};

const OBO: &str = "format-version: 1.2
data-version: releases/2020-01-01
default-namespace: ns

[Term]
id: X:1
name: root

[Term]
id: X:2
name: a
alt_id: X:9
is_a: X:1 ! root

[Term]
id: X:3
name: b
is_a: X:1 {source=\"x\"} ! root
relationship: BFO:0000050 X:2 ! a

[Term]
id: X:4
name: gone
is_obsolete: true
replaced_by: X:2

[Typedef]
id: BFO:0000050
name: part of
";

#[test]
fn parse_tags() {
    let o = Obo::parse(OBO.as_bytes()).unwrap();
    assert_eq!(o.data_version.as_deref(), Some("releases/2020-01-01"));
    assert_eq!(o.sorted_ids(), ["X:1", "X:2", "X:3"]);
    assert_eq!(o.relations, ["is_a", "part_of"]);
    assert_eq!(o.alt["X:9"], o.by_id["X:2"]);
    let x3 = &o.terms[o.by_id["X:3"]];
    assert_eq!(x3.parents, [(0, "X:1".to_string()), (1, "X:2".to_string())]);
    assert_eq!(x3.namespace, "ns");
    assert_eq!(o.terms[o.by_id["X:4"]].replaced_by, ["X:2"]);
}

/// 0 <- 1 <- 3, 0 <- 2 <- 3, and a cycle 4 <-> 5 under 3.
fn diamond() -> Graph {
    Graph::new(vec![
        vec![],
        vec![0],
        vec![0],
        vec![1, 2],
        vec![3, 5],
        vec![4],
    ])
}

#[test]
fn closure_order_depth_and_cycles() {
    let g = diamond();
    assert_eq!(g.closure.row(3), [0, 1, 2, 3]);
    assert_eq!(g.closure.row(4), [0, 1, 2, 3, 4, 5]);
    assert_eq!(g.closure.row(5), g.closure.row(4));
    assert_eq!(g.depth, [0, 1, 1, 2, 3, 3]);
    assert_eq!(g.descendants(1), [1, 3, 4, 5]);
    let pos = |t: i32| g.topo.iter().position(|&x| x == t).unwrap();
    assert!(pos(3) < pos(1) && pos(3) < pos(2) && pos(1) < pos(0) && pos(4) < pos(3));
}

#[test]
fn max_merge() {
    // columns: term 3 -> ancestors, term 2 -> {0, 2}
    let map = Csr::from_rows([vec![0, 1, 2, 3], vec![0, 2]]);
    let x = SparseView {
        indptr: &[0, 2, 2],
        indices: &[0, 1],
        data: &[0.25, 0.75],
    };
    let y = map_max(&x, &map, 4).unwrap();
    assert_eq!(y.indptr, [0, 4, 4]);
    assert_eq!(y.indices, [0, 1, 2, 3]);
    assert_eq!(y.data, [0.75, 0.25, 0.75, 0.25]);
}

#[test]
fn accretion() {
    // proteins: {1}, {2}, {3}; propagated {0,1}, {0,2}, {0,1,2,3}
    let g = Graph::new(vec![vec![], vec![0], vec![0], vec![1, 2]]);
    let x = SparseView {
        indptr: &[0, 1, 2, 3],
        indices: &[1, 2, 3],
        data: &[1.0; 3],
    };
    let ia = information_accretion(&x, &g, &[0; 4], 0.0).unwrap();
    // term 1: 2 of 3 proteins with the root; term 3: 1 of the 1 protein with both parents
    let want = [0.0, -(2.0f64 / 3.0).log2(), -(2.0f64 / 3.0).log2(), 0.0];
    for (a, b) in ia.iter().zip(want) {
        assert!((a - b).abs() < 1e-12, "{ia:?}");
    }
    let ia = information_accretion(&x, &g, &[0; 4], 1.0).unwrap();
    assert!((ia[1] + (3.0f64 / 4.0).log2()).abs() < 1e-12);
}
