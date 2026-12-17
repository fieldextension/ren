from collections.abc import Callable, Generator, Hashable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import InitVar, dataclass, field
from typing import Any, Concatenate, Never, Self, overload
from types import MethodType

from ren.container import PolyContainer
from ren.tree import Spec, replace
from ren.allocator import BufferSpec
from ren.backend import GraphRunner
from ren.buffer import Buffer
from ren.device import Device
from ren.dtype import DType
from ren.engine.realize import bind_alloc, bind_extern, capturing, compile_linear, link_linear, make_graph, run_linear
from ren.engine.schedule import schedule
from ren.ir import Node, Op
from ren.ir.call import get_output_slots
from ren.poly import Poly, _pending_polys, realize
from ren.prof import trace
from ren.ring import Domain, RingSpec
from ren.utils import disable_gc, unwrap

MAX_PLANS = 16
_JIT_CONTEXT: ContextVar[tuple[Hashable, object | None]] = ContextVar("JIT_CONTEXT", default=(None, None))


@dataclass(frozen=True, slots=True)
class RealizedArgSpec:
    ring: RingSpec
    size: int
    dtype: DType
    device: str
    domain: Domain | None
    buffer_slot: int


ArgSpec = RealizedArgSpec | Node | int  # A repeated Poly refers to its first position.


def _specs_and_bufs(arg_polys: list[Poly]) -> tuple[tuple[ArgSpec, ...], list[Buffer]]:
    specs: list[ArgSpec] = []
    first: dict[int, int] = {}
    buffer_slots: dict[Buffer, int] = {}
    for position, poly in enumerate(arg_polys):
        if (source := first.get(id(poly))) is not None:
            specs.append(source)
            continue
        first[id(poly)] = position
        node = poly.node
        base = node.base
        if (realized := base.realized) is None:
            if poly.device is None:
                specs.append(node)
                continue
            realize(*arg_polys)
            if poly.device is not None and not poly.is_realized:
                raise RuntimeError("ren.jit: input Poly did not realize")
            return _specs_and_bufs(arg_polys)
        buffer_slot = buffer_slots.setdefault(realized, len(buffer_slots))
        specs.append(RealizedArgSpec(poly.ring, base.size, base.dtype, base.device, poly.domain, buffer_slot))
    return tuple(specs), list(buffer_slots)


# Static (frozen) argument values baked into the captured graph as constants.
_STATIC_TYPES = bool | int | float | complex | str | bytes | type(None)


def _collect_scalars(args: tuple, kwargs: dict) -> tuple:
    """Top-level non-Poly static args, to detect values frozen into the captured graph that silently differ on replay."""
    # TODO: top-level only -- closure-captured values and metadata nested in
    # containers still need symbolic tracking.
    scalars: list = [a for a in args if isinstance(a, _STATIC_TYPES)]
    scalars += [(k, kwargs[k]) for k in sorted(kwargs) if isinstance(kwargs[k], _STATIC_TYPES)]
    return tuple(scalars)


def _capture_inputs(args: tuple, kwargs: dict, polys: list[Poly], specs: tuple[ArgSpec, ...]) -> tuple[tuple, dict]:
    """Give explicit inputs their own EXTERN slots.

    If f(x) returns x + bias and we capture f(bias), replay must replace x and keep bias fixed.
    """
    replacements = {
        id(p): Poly(p.node.base.as_extern(spec.buffer_slot).as_ring(p.ring, p.domain))
        for p, spec in zip(polys, specs, strict=True)
        if isinstance(spec, RealizedArgSpec)
    }
    return replace((args, kwargs), lambda p: replacements.get(id(p), p), leaf=Poly)


def _bound_outputs(linear: Node) -> Generator[Node]:
    for call in linear.src:
        for slot in get_output_slots(call.body):
            if (base := call.inputs[slot].storage_base).op is Op.BUFFER:
                yield base


def _parameterize(linear: Node, outputs: dict[Node, Node]) -> Node:
    """Turn inputs and dynamic outputs into replay parameters.

    Mark private buffers as ALLOC so the planner can reuse their storage across realize() calls.
    """
    live = Node.sink(*(p.node for p in list(_pending_polys))).toposort()

    def bind(n: Node) -> Node | None:
        if n.op is Op.EXTERN:
            return Node.param(n.arg.slot, n)
        if n.op is Op.BUFFER:
            if n in outputs:
                return outputs[n]
            if n not in live and not n.buffer.is_allocated():
                return Node.alloc(n.device, n.size, n.dtype)
        return None

    return linear.map(bind)


def _prepare_prune(linear: Node) -> Node:
    """Execute input-independent calls once and return the replay calls."""
    changing: set[Node] = set()
    replay, onetime = [], []
    for call in linear.src:
        storage = [source.storage_base for source in call.inputs]
        if any(s.op is Op.EXTERN or s in changing for s in storage):
            changing.update(storage[slot] for slot in get_output_slots(call.body))
            replay.append(call)
        else:
            onetime.append(call)
    if not onetime:
        return linear

    # Keep values computed once in dedicated buffers so replay can read them on every invocation.
    once = linear.replace(src=tuple(onetime))
    kept = {alloc: bind_alloc(alloc) for alloc in once.toposort() if alloc.op is Op.ALLOC}
    run_linear(link_linear(compile_linear(once.substitute(kept))))
    return linear.replace(src=tuple(replay)).substitute(kept)


def _copy_outputs(polys: list[Poly]) -> list[Poly] | None:
    """Copy returned inputs and views into buffers sized for the result."""
    copies: dict[Node, Poly] = {}
    for p in polys:
        if (base := p.node.base).op in {Op.EXTERN, Op.BUFFER_VIEW} and base not in copies:
            copies[base] = p.clone()
    if not copies:
        return None

    realize(*copies.values())
    replacements = {p: Poly(copies[p.node.base].node.as_ring(p.ring, p.domain)) for p in dict.fromkeys(polys) if p.node.base in copies}
    return [replacements.get(p, p) for p in polys]


@dataclass(slots=True)
class _OutputPlan:
    """Record which buffers to allocate on replay and how to rebuild the return value."""

    specs: tuple[tuple[str, int, BufferSpec], ...]
    build: Callable[[list[Buffer]], Any]

    def acquire(self) -> list[Buffer]:
        return [Buffer(*spec).allocate() for spec in self.specs]

    @classmethod
    def capture(cls, spec: Spec[Any], polys: list[Poly], linear: Node, input_count: int) -> tuple[_OutputPlan, dict[Node, Node]]:
        written = set(_bound_outputs(linear))
        params: dict[Node, Node] = {}
        indices: dict[Poly, int] = {}
        positions = [indices.setdefault(p, len(indices)) for p in polys]
        initial: list[Poly | None] = [None] * len(indices)
        outputs: list[tuple[int, int, RingSpec, Domain]] = []
        for p, i in indices.items():
            if (base := p.node.base) not in written:
                initial[i] = p
                continue
            ring = p.ring
            if base.dtype is not ring.dtype or base.size != ring.storage_size:
                raise ValueError(f"ren.jit: output storage does not match {ring}, got {base.size} elements of {base.dtype}")
            if base not in params:
                params[base] = Node.param(input_count + len(params), base)
            outputs.append((i, params[base].arg.slot, ring, unwrap(p.domain)))

        from_buffer = Poly._from_buffer

        def build(bindings: list[Buffer]) -> Any:
            values = initial.copy()
            for i, slot, ring, domain in outputs:
                values[i] = from_buffer(bindings[slot], ring, domain)
            return spec.unflatten(values[i] for i in positions)

        return cls(tuple((n.device, n.buffer.nbytes, n.buffer.options) for n in params), build), params


@dataclass(slots=True, eq=False, weakref_slot=True)
class CapturedPlan:
    """Parameterized replay plan for one argument and context specialization."""

    linear: Node
    bindings: InitVar[list[Buffer]]
    output_plan: _OutputPlan
    fixed_writes: set[Buffer] = field(init=False)
    frozen_scalars: tuple = ()
    owner: object | None = None  # Keeps resources referenced by the specialization key alive.
    runner: GraphRunner | None = field(init=False)

    def __post_init__(self, bindings: list[Buffer]) -> None:
        """Track fixed storage written on replay and build the single-device runner when available."""
        self.fixed_writes = {base.buffer.base for base in _bound_outputs(self.linear)}
        self.runner = make_graph(self.linear, bindings)

    def run(self, bindings: list[Buffer]) -> None:
        if self.runner is not None:
            self.runner(bindings)
        else:
            run_linear(self.linear, bindings)

    def replay(self, bindings: list[Buffer]) -> Any:
        """Resolve replay inputs and re-run this captured plan."""
        with trace("jit.replay"):
            if self.fixed_writes:
                for input_idx, input_buf in enumerate(bindings):
                    if input_buf.base not in self.fixed_writes:
                        continue
                    bindings[input_idx] = Buffer(input_buf.device, input_buf.nbytes, input_buf.options).copy_from(input_buf)

            bindings.extend(self.output_plan.acquire())
            self.run(bindings)
            return self.output_plan.build(bindings)

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()
            self.runner = None


class jit[**P, R]:
    """Capture a computation and replay it with new inputs.

    During capture, ``realize()`` records work that runs after the function returns.
    With ``@jit(prune=True)``, calls that don't depend on the inputs run only once.
    Treat arguments as read-only. Ren may rebuild containers with symbolic Polys.
    Return any results you need outside the function.

    A jitted method captures the values it reads from ``self``. Pass changing
    values as arguments or call ``obj.method.clear_jit()`` after replacing a field.
    Each instance needs a writable ``__dict__`` to cache its methods. Keep that
    instance out of the input data. For static methods, put ``@staticmethod`` above ``@jit``.

    By default, replay writes results to fresh buffers so earlier results and
    their lazy clones stay valid. Use ``static_output=True`` to reuse the same
    output object if you finish using each result before the next call.
    """

    @overload
    def __new__(cls, fn: Callable[P, R], *, prune: bool = False, static_output: bool = False) -> Self: ...

    @overload
    def __new__[**Q, S](cls, fn: None = None, *, prune: bool = False, static_output: bool = False) -> Callable[[Callable[Q, S]], jit[Q, S]]: ...

    def __new__(cls, fn=None, *, prune: bool = False, static_output: bool = False):
        if fn is None:

            def decorate[**Q, S](fn: Callable[Q, S]) -> jit[Q, S]:
                if not callable(fn):
                    raise TypeError("jit decorator expected a function")
                return jit(fn, prune=prune, static_output=static_output)

            return decorate
        return super().__new__(cls)

    def __init__(self, fn: Callable[P, R], *, prune: bool = False, static_output: bool = False):
        if not callable(fn):
            raise TypeError("jit decorator expected a function")
        self.fn = fn
        self._name = getattr(fn, "__name__", None)
        self.prune = prune
        self.static_output = static_output
        self._plans: dict[tuple[tuple[ArgSpec, ...], Hashable, str | None], CapturedPlan] = {}

    @staticmethod
    @contextmanager
    def scope(key: Hashable, *, owner: object | None = None) -> Generator[None]:
        """Specialize JIT calls in this scope and retain owner in captured plans."""
        with _JIT_CONTEXT.set((key, owner)):
            yield

    def __set_name__(self, owner, name: str) -> None:
        self._name = name

    @overload
    def __get__(self, obj: None, _=None) -> Never: ...

    @overload
    def __get__[T, **Q](self: Callable[Concatenate[T, Q], R], obj: T, _=None) -> jit[Q, R]: ...

    def __get__(self, obj, _=None):
        if obj is None:
            raise TypeError("ren.jit: call a jitted method on an instance")
        cache = vars(obj)
        if self._name not in cache:
            cache[self._name] = jit(MethodType(self.fn, obj), prune=self.prune, static_output=self.static_output)
        return cache[self._name]

    def clear_jit(self) -> None:
        """Release all plans for this callable. The next call captures a new plan."""
        if self in capturing:
            raise RuntimeError("ren.jit: clear_jit() called during capture")
        for plan in self._plans.values():
            plan.close()
        self._plans.clear()

    def add_export(self, body: Node, bindings: tuple[Node, ...]) -> None:
        """Bind slots before combining calls because each export numbers its slots from zero."""
        with trace("schedule"):
            linear = schedule(body)
        bound = linear.map(lambda n: bind_extern(n, bindings))
        self._calls.extend(bound.src)

    def _capture(
        self,
        args: tuple,
        kwargs: dict,
        plan_key: tuple[tuple[ArgSpec, ...], Hashable, str | None],
        input_bufs: list[Buffer],
        frozen_scalars: tuple,
        owner: object | None,
    ) -> Any:
        """Capture and build the replay plan for one argument specialization."""
        if len(self._plans) >= MAX_PLANS:
            raise RuntimeError(f"ren.jit: too many captured plans ({len(self._plans)})")
        with trace("jit.capture"):
            assert not capturing, "ren.jit: nested capture invariant violated"
            self._calls: list[Node] = []
            capturing.append(self)
            try:
                ret = self.fn(*args, **kwargs)

                out_polys, output_spec = PolyContainer.flatten(ret)
                if not out_polys:
                    raise TypeError("ren.jit: outputs must contain at least one Poly")

                realize(*out_polys)
                if (copies := _copy_outputs(out_polys)) is not None:
                    out_polys = copies
                    ret = output_spec.unflatten(out_polys)
                linear = Node.linear(*self._calls)
            finally:
                capturing.pop()
                del self._calls

            if self.prune:
                linear = _prepare_prune(linear)

            if self.static_output:
                output_plan, params = _OutputPlan(specs=(), build=lambda _: ret), {}
            else:
                output_plan, params = _OutputPlan.capture(output_spec, out_polys, linear, len(input_bufs))

            capture_bindings = input_bufs + [n.buffer for n in params]
            linear = _parameterize(linear, params)
            linear = link_linear(compile_linear(linear))

            plan = CapturedPlan(linear, capture_bindings, output_plan, frozen_scalars, owner)
            plan.run(capture_bindings)
            self._plans[plan_key] = plan
            return ret

    @disable_gc()
    def __call__(self, /, *args: P.args, **kwargs: P.kwargs) -> R:
        if capturing:
            raise RuntimeError("ren.jit: nested jit is not supported")

        # TODO: Reject Polys hidden in subclasses of tree's opaque scalar types, or require explicit static opt-in.
        # TODO: Preserve positional/keyword argument bindings; matching Poly specs alone cannot detect swapped inputs.
        arg_polys = PolyContainer.polys(*args, *(kwargs[key] for key in sorted(kwargs)))
        if not arg_polys:
            raise RuntimeError("ren.jit: function must receive at least one Poly argument")
        arg_specs, input_bufs = _specs_and_bufs(arg_polys)
        scalars = _collect_scalars(args, kwargs)
        context_key, owner = _JIT_CONTEXT.get()
        plan_key = (arg_specs, context_key, Device._override)

        if (plan := self._plans.get(plan_key)) is not None:
            if scalars != plan.frozen_scalars:
                raise RuntimeError(
                    f"ren.jit: non-Poly scalar arg changed (captured {plan.frozen_scalars}, got {scalars}); "
                    f"jit freezes it at capture. Pass varying values as Poly arguments, or clear_jit() to re-capture."
                )
            return plan.replay(input_bufs)
        capture_args, capture_kwargs = _capture_inputs(args, kwargs, arg_polys, arg_specs)
        return self._capture(capture_args, capture_kwargs, plan_key, input_bufs, scalars, owner)
