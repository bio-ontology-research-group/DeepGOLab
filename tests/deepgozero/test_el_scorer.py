"""ELEmbedding scorer on a 5-class toy ontology, every number computed by hand (see the comments).

Classes A..E = GO:0000001..5, dimension 2, margin 0.1, relation R = RO:0002211, hasFunction = last relation row.

    centre  A=(0,0)  B=(3,4)  C=(1,0)  D=(0,2)  E=(0,5)
    radius  A=.5     B=1.0    C=.2     D=.3     E=.4        (stored with a minus sign on A to test |.|)
    f(R)=(1,1)   f(hasFunction)=(.5,-1)
Axioms: A<=B (NF1); A&B<=C (NF2); R some C <= D (NF3, authors' numbering); D <= R some E (NF4).
"""
import numpy as np
import pytest
import torch
from deepgolab.axioms import read_axioms
from deepgolab.nn import el  # noqa: F401  (registers the scorer)
from deepgolab.nn.el import ELEmbeddingScorer
from deepgolab.registry import build
from deepgolab.types import OntologyMismatch, TermSpace
from torch import nn

REL = "toy:2021-11-16:abcd1234"
IDS = [f"GO:000000{i}" for i in range(1, 6)]
TERMS = TermSpace(REL, np.array(IDS, dtype=object))
NORM = """\
GO_0000001 SubClassOf GO_0000002
GO_0000001 and GO_0000002 SubClassOf GO_0000003
RO_0002211 some GO_0000003 SubClassOf GO_0000004
GO_0000004 SubClassOf RO_0002211 some GO_0000005
"""
CENTRES = [(0, 0), (3, 4), (1, 0), (0, 2), (0, 5)]
RADII = [-0.5, 1.0, 0.2, 0.3, 0.4]


@pytest.fixture()
def scorer(tmp_path, request):
    p = tmp_path / "go.norm"
    p.write_text(NORM)
    kw = getattr(request, "param", {})
    s = ELEmbeddingScorer(2, TERMS, axioms=p, **kw)
    with torch.no_grad():
        s.go_embed.weight.copy_(torch.tensor(CENTRES, dtype=torch.float32))
        s.go_rad.weight.copy_(torch.tensor(RADII, dtype=torch.float32).view(-1, 1))
        s.rel_embed.weight.copy_(torch.tensor([[1.0, 1.0], [0.5, -1.0]]))
    s.go_norm = nn.Identity()  # exact values; the batch-norm path is tested separately
    return s


def test_shapes_and_registry(scorer):
    assert scorer.n_classes == 5 and scorer.rel_embed.num_embeddings == 2 and scorer.has_function == 1
    s = build("scorer", {"name": "el_embedding"}, in_dim=2, terms=TERMS)  # no axioms: no regularizer
    assert isinstance(s, ELEmbeddingScorer) and float(s.regularizer()) == 0.0


def test_score(scorer):
    # h=(2,1):  logit(C) = h.(f(C)+f(hF)) + |rad C| = (2,1).(1.5,-1) + .2 = 2.2 ;  logit(A) = (2,1).(.5,-1) + .5 = .5
    h = torch.tensor([[2.0, 1.0]])
    logits = scorer(h)
    assert logits.shape == (1, 5)
    assert logits[0, 2].item() == pytest.approx(2.2, abs=1e-6)
    assert logits[0, 0].item() == pytest.approx(0.5, abs=1e-6)
    # B: (2,1).((3,4)+(.5,-1)) + 1 = (2,1).(3.5,3) + 1 = 10 + 1 = 11 ; D: (2,1).((0,2)+(.5,-1)) + .3 = (2,1).(.5,1)+.3 = 2.3
    assert logits[0, 1].item() == pytest.approx(11.0, abs=1e-6)
    assert logits[0, 3].item() == pytest.approx(2.3, abs=1e-6)
    assert torch.sigmoid(logits[0, 2]).item() == pytest.approx(0.9002495, abs=1e-6)


def test_nf1(scorer):
    # A<=B: |A-B| = 5, + r_A - r_B = .5 - 1 = -.5 -> 4.5, - margin = 4.4
    assert scorer.nf1_loss(scorer.nf1).item() == pytest.approx(4.4, abs=1e-6)


def test_nf2(scorer):
    # A&B<=C: |A-B|=5, r_A+r_B=1.5 -> 5-1.5-.1 = 3.4 ; |C-A|=1, r_A=.5 -> .4 ;
    # |C-B| = sqrt(4+16) = 4.472136, r_B=1 -> 3.372136 ; sum 7.172136  (authors' code: -r_d in the 3rd term, no 4th)
    assert scorer.nf2_loss(scorer.nf2).item() == pytest.approx(7.172136, abs=1e-5)


def test_nf3(scorer):
    # R some C <= D: c + f(R) - d = (1+1-0, 0+1-2) = (2,-1), norm sqrt5 = 2.236068 ; + r_C - r_D = .2-.3 ; - .1
    assert scorer.nf3_loss(scorer.nf3).item() == pytest.approx(2.236068 + 0.2 - 0.3 - 0.1, abs=1e-5)


def test_nf4_authors(scorer):
    # D <= R some E: c - (d + f(R)) = (0,2) - (1,6) = (-1,-4), norm sqrt17 = 4.1231056.
    # authors' code takes the radius of "C" from table row index(R)=0, i.e. class A (|-.5| = .5):
    # 4.1231056 - .5 - r_E(.4) - .1 = 3.1231056
    assert scorer.nf4_loss(scorer.nf4).item() == pytest.approx(3.1231056, abs=1e-5)


@pytest.mark.parametrize("scorer", [{"nf4_radius": "class"}], indirect=True)
def test_nf4_class_radius(scorer):
    # same with r_D = .3: 4.1231056 - .3 - .4 - .1
    assert scorer.nf4_loss(scorer.nf4).item() == pytest.approx(3.3231056, abs=1e-5)


def test_regularizer_is_sum_of_four(scorer):
    # 4.4 + 7.172136 + 2.036068 + 3.1231056
    assert scorer.regularizer().item() == pytest.approx(4.4 + 7.172136 + 2.036068 + 3.1231056, abs=1e-4)


def test_margin_zero_clamp(scorer):
    # a satisfied axiom costs 0: move A inside B (A=(3,4), r_A=.5 -> dist 0 + .5 - 1 = -.5)
    with torch.no_grad():
        scorer.go_embed.weight[0] = torch.tensor([3.0, 4.0])
    assert scorer.nf1_loss(scorer.nf1).item() == 0.0


def test_batchnorm_path(tmp_path):
    # Two NF1 axioms A<=B and C<=D; the centres of each column are batch-normalised separately
    # (as in the authors' class_dist).  Column c = rows A=(0,0), C=(1,0): feature 0 -> -+1, feature 1 -> 0.
    # Column d = rows B=(3,4), D=(0,2): feature 0 -> (+1,-1), feature 1 -> (+1,-1)   (|x| = 0.99999 up to eps)
    # axiom 1: c=(-1,0) d=(1,1): |diff| = sqrt(5) ; + .5 - 1 - .1 = 1.636068
    # axiom 2: c=(1,0)  d=(-1,-1): |diff| = sqrt(5) ; + .2 - .3 - .1 = 2.036068 ; mean 1.836068
    p = tmp_path / "go.norm"
    p.write_text("GO_0000001 SubClassOf GO_0000002\nGO_0000003 SubClassOf GO_0000004\n")
    s = ELEmbeddingScorer(2, TERMS, axioms=p)
    with torch.no_grad():
        s.go_embed.weight.copy_(torch.tensor(CENTRES, dtype=torch.float32))
        s.go_rad.weight.copy_(torch.tensor(RADII, dtype=torch.float32).view(-1, 1))
    s.train()
    assert s.nf1_loss(s.nf1).item() == pytest.approx(1.836068, abs=2e-4)


def test_zero_shot_extra_class(tmp_path):
    # an axiom class outside the term space gets an id >= n_terms and can be scored with score_classes
    p = tmp_path / "go.norm"
    p.write_text("GO_0000099 SubClassOf GO_0000001\n")
    ax = read_axioms(p, TERMS)
    s = ELEmbeddingScorer(2, TERMS, axioms=ax)
    assert s.n_classes == 6 and ax.class_index()["GO:0000099"] == 5
    with torch.no_grad():
        s.go_embed.weight[5] = torch.tensor([1.0, 2.0])
        s.go_rad.weight[5] = -0.25
        s.rel_embed.weight[-1] = torch.tensor([0.5, -1.0])
    out = s.score_classes(torch.tensor([[2.0, 1.0]]), torch.tensor([5]))
    # (2,1).((1,2)+(.5,-1)) + .25 = (2,1).(1.5,1) + .25 = 4.25
    assert out.item() == pytest.approx(4.25, abs=1e-6)
    assert s(torch.tensor([[2.0, 1.0]])).shape == (1, 5)


def test_release_mismatch(tmp_path):
    p = tmp_path / "go.norm"
    p.write_text(NORM)
    with pytest.raises(OntologyMismatch):
        ELEmbeddingScorer(2, TERMS, axioms=p, axiom_release="toy:1999-01-01:00000000")
    ax = read_axioms(p, TermSpace("toy:1999-01-01:00000000", TERMS.terms))
    with pytest.raises(OntologyMismatch):
        ELEmbeddingScorer(2, TERMS, axioms=ax)


def test_gradients_reach_all_tables(scorer):
    scorer.train()
    scorer.regularizer().backward()
    assert scorer.go_embed.weight.grad is not None and scorer.rel_embed.weight.grad is not None
    assert scorer.go_rad.weight.grad.abs().sum() > 0


def test_multistep_scheduler():
    # DeepGOZero: Adam lr 5e-4, MultiStepLR milestones [5, 20], gamma 0.1 -> lr 5e-4 for epochs 0-4,
    # 5e-5 for epochs 5-19 and 5e-6 from epoch 20 on.
    from deepgolab.nn.trainer import TrainerConfig, make_optimizer, make_scheduler

    cfg = TrainerConfig(lr=5e-4, scheduler="multistep", scheduler_params={"milestones": [5, 20], "gamma": 0.1})
    opt = make_optimizer([nn.Parameter(torch.zeros(1))], cfg)
    sched = make_scheduler(opt, cfg)
    seen = {}
    for epoch in range(22):
        seen[epoch] = opt.param_groups[0]["lr"]
        sched.step()
    assert seen[0] == seen[4] == pytest.approx(5e-4) and seen[5] == seen[19] == pytest.approx(5e-5)
    assert seen[20] == seen[21] == pytest.approx(5e-6)
