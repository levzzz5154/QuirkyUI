package ai.quirkyui.torch

import java.util.IdentityHashMap

/**
 * Deterministic RAII scope for native LibTorch tensors.
 *
 * All [Tensor] instances allocated inside a [tensorScope] block are automatically tracked
 * and closed immediately on block exit (freeing GPU VRAM without waiting for GC),
 * except any tensors explicitly kept or returned from the block.
 */
class TensorScope internal constructor(
    private val parent: TensorScope?,
) : AutoCloseable {
    private val tracked = IdentityHashMap<Tensor, Boolean>()
    private var closed = false

    fun track(tensor: Tensor): Tensor {
        if (!closed) {
            tracked[tensor] = java.lang.Boolean.TRUE
        }
        return tensor
    }

    /** Detaches [tensor] from this scope and promotes it to the parent scope (if any). */
    fun keep(tensor: Tensor): Tensor {
        tracked.remove(tensor)
        parent?.track(tensor)
        return tensor
    }

    fun keep(tensors: Iterable<Tensor>) {
        for (t in tensors) keep(t)
    }

    /** Explicitly frees a tensor early inside a long loop. */
    fun release(tensor: Tensor) {
        tracked.remove(tensor)
        tensor.close()
    }

    override fun close() {
        if (closed) return
        closed = true
        val toClose = tracked.keys.toList()
        tracked.clear()
        for (t in toClose) {
            t.close()
        }
    }

    companion object {
        private val stack = ThreadLocal.withInitial { ArrayDeque<TensorScope>() }

        internal fun currentOrNull(): TensorScope? {
            val dq = stack.get()
            return if (dq.isEmpty()) null else dq.last()
        }

        @PublishedApi
        internal fun push(): TensorScope {
            val dq = stack.get()
            val scope = TensorScope(if (dq.isEmpty()) null else dq.last())
            dq.addLast(scope)
            return scope
        }

        @PublishedApi
        internal fun pop(scope: TensorScope) {
            val dq = stack.get()
            if (dq.isNotEmpty() && dq.last() === scope) {
                dq.removeLast()
            }
        }
    }
}

/**
 * Runs [block] inside a deterministic [TensorScope].
 * If [block] returns a [Tensor], [Pair]<[Tensor], [Tensor]>, or [List]<[Tensor]>,
 * the returned tensor(s) are automatically promoted out of the scope while all intermediates are freed.
 */
inline fun <T> tensorScope(block: TensorScope.() -> T): T {
    val scope = TensorScope.push()
    var success = false
    try {
        val result = scope.block()
        when (result) {
            is Tensor -> scope.keep(result)
            is Pair<*, *> -> {
                if (result.first is Tensor) scope.keep(result.first as Tensor)
                if (result.second is Tensor) scope.keep(result.second as Tensor)
            }
            is Triple<*, *, *> -> {
                if (result.first is Tensor) scope.keep(result.first as Tensor)
                if (result.second is Tensor) scope.keep(result.second as Tensor)
                if (result.third is Tensor) scope.keep(result.third as Tensor)
            }
            is List<*> -> {
                for (item in result) {
                    if (item is Tensor) scope.keep(item)
                }
            }
        }
        success = true
        return result
    } finally {
        TensorScope.pop(scope)
        scope.close()
    }
}

/**
 * Runs [block] without attaching newly created tensors to any enclosing [TensorScope]
 * (useful for loading persistent model weights that must outlive the current call).
 */
inline fun <T> untrackedScope(block: () -> T): T {
    val scope = TensorScope.push()
    return try {
        val result = block()
        result
    } finally {
        // Do NOT close tensors created inside untrackedScope; just discard the sentinel scope
        TensorScope.pop(scope)
    }
}
