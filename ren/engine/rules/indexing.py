from ren.engine.pattern import pat, rules
from ren.ir import AxisType, GroupOp, Node, Op
from ren.ring import Domain


def index_offset(node: Node, idx: Node, n: int) -> int | None:
    """Constant offset from the output index, aligned to an RNS limb."""
    if node is idx:
        return 0
    if node.op is not Op.ADD or node.src[0] is not idx:
        return None
    offset = node.src[1].const_val
    return offset if offset is not None and offset >= 0 and offset % n == 0 else None


def is_conversion_store_value(value: Node) -> bool:
    base = value.base
    # Quotient views stay fused with the expression that produces them.
    return base.op in GroupOp.Conversion and base.view_offset is None


def _index_const(value: Node, idx: Node) -> Node:
    """A constant polynomial contributes at coefficient zero, or at every NTT coordinate."""
    ring, domain = value.arg
    reduced = value.src[0].mod_reduce(ring)
    if domain is Domain.NTT:
        return reduced
    assert domain is Domain.COEFF
    return (idx & (ring.n - 1)).eq(0).where(reduced, Node.const(0).mod_reduce(ring))


def _read(value: Node, idx: Node) -> Node:
    x = value.base
    if x.op is Op.CONST:
        return _index_const(value, idx) if value.op is Op.AS_RING else x
    indexed = x.index(idx)
    return indexed.load() if x.op is Op.PARAM else indexed


def _add_range(target: Node, value: Node) -> Node | None:
    # Conversions and samplers write whole buffers.
    if value.base.op is Op.RANDOM or is_conversion_store_value(value):
        return None
    idx = Node.range(target.size, 0, AxisType.WEAK)
    return target.index(idx).store(_read(value, idx)).end(idx)


def _index_view(view: Node, x: Node, idx: Node) -> Node | None:
    if (offset := view.view_offset) is None:
        return None
    return _read(x, idx + offset)


# Push each output index through the expression before stripping its ring.
indexify = rules([
    (pat.target(Op.PARAM).unwrap(Op.AS_RING).store(pat.value), _add_range),
    (pat.view(Op.TO_RING, pat.x).index(pat.idx), _index_view),
    (pat.n(GroupOp.Elementwise).index(pat.idx), lambda n, idx: n.replace(src=tuple(_read(s, idx) for s in n.src))),
])
