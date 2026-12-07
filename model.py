"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
def prod(shape):
    # TODO: Multiply together the elements of a shape tuple to get the total number of elements.
    p = 1
    for i in shape : 
        p = p * i
    return(p)

# Step 2 - argsort
def argsort(values):
    # TODO: Return the indices that would sort values in ascending order.
    indices = sorted(range(len(values)), key=lambda i: values[i])
    return(indices)

# Step 3 - make_op_enums
from enum import Enum, auto


def make_op_enums():
  class UnaryOps(Enum):
    NEG = auto()
    RELU = auto()
    LOG = auto()
    EXP = auto()
    SQRT = auto()
    SIGMOID = auto()

  class BinaryOps(Enum):
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    CMPLT = auto()
    MAX = auto()

  class ReduceOps(Enum):
    SUM = auto()
    MAX = auto()

  class MovementOps(Enum):
    RESHAPE = auto()
    EXPAND = auto()
    PERMUTE = auto()

  return UnaryOps, BinaryOps, ReduceOps, MovementOps

# Step 4 - LazyBuffer
import numpy as np
class LazyBuffer:

    def __init__(self, np_array):
        # TODO: wrap np_array as an ndarray and expose shape and dtype
        self._np = np.array(np_array,dtype = np.float64)
        self.shape = self._np.shape
        self.dtype = self._np.dtype

        pass

# Step 5 - lazybuffer_const
def const(value, shape):
  return LazyBuffer(np.full(shape, value, dtype=np.float32))


LazyBuffer.const = staticmethod(const)

# Step 6 - rand
def rand(shape, seed=None):
  rng = np.random.default_rng(seed)
  return LazyBuffer(rng.random(shape, dtype=np.float32))

# Step 7 - lazybuffer_unary_e
def e(self, op):
    # TODO: apply a unary elementwise op (NEG, RELU, LOG, EXP, SQRT, SIGMOID)
    if op == UnaryOps.NEG :
        return(LazyBuffer(-self._np))
    if op == UnaryOps.RELU :
        return(LazyBuffer(np.maximum(np.float32(0.0), self._np)))
    if op == UnaryOps.LOG :
        return(LazyBuffer(np.log(self._np)))
    if op == UnaryOps.EXP :
        return(LazyBuffer(np.exp(self._np)))
    if op == UnaryOps.SQRT :
        return(LazyBuffer(np.sqrt(self._np)))
    if op == UnaryOps.SIGMOID :
        return(LazyBuffer(np.float32(1.0)/(np.float32(1.0)+np.exp(-1 * self._np))))
LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
def lazybuffer_binary_e(self, op, other):
    # TODO: apply a binary elementwise op between two LazyBuffers, return a new LazyBuffer
    if op == BinaryOps.ADD :
        return(LazyBuffer(other._np + self._np))
    if op == BinaryOps.SUB :
        return(LazyBuffer(self._np - other._np))
    if op == BinaryOps.MUL :
        return(LazyBuffer(other._np * self._np))
    if op == BinaryOps.DIV :
        return(LazyBuffer(self._np / other._np))
    if op == BinaryOps.CMPLT :
        return(LazyBuffer((self._np < other._np).astype(np.float32)))
    if op == BinaryOps.MAX :
        return(LazyBuffer(np.maximum(other._np,self._np)))
    pass

# Step 9 - lazybuffer_r
def r(self, op, axis):
    # TODO: reduce the underlying array along axis (SUM or MAX), keeping reduced dims as size 1
    if op == ReduceOps.SUM :
        return(LazyBuffer(np.sum(self._np,axis = axis,keepdims=True)))
    if op == ReduceOps.MAX :
        return(LazyBuffer(np.max(self._np,axis = axis,keepdims=True)))
            
    pass

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    # TODO: return a new LazyBuffer with the array reshaped to new_shape
    return(LazyBuffer(self._np.reshape(new_shape)))
    pass

# Step 11 - lazybuffer_expand
def expand(self, new_shape):
    # TODO: broadcast this buffer's size-1 dims out to new_shape
    return(LazyBuffer(np.broadcast_to(self._np,new_shape)))

# Step 12 - lazybuffer_permute
def permute(self, order):
    # TODO: return a new LazyBuffer with axes reordered according to order
    return(LazyBuffer(np.transpose(self._np,order)))
    pass

# Step 13 - Function
class Function:

  def __init__(self, *tensors):
    self.needs_input_grad = list(t.requires_grad for t in tensors)
    self.requires_grad = (True if any(self.needs_input_grad) else None if None in self.needs_input_grad else False)
    if self.requires_grad:
        self.parents = tensors    
    "dans cette derniere ligne on pointe vers les antécédents du resultat par la fonction ou bien vers rien si les antécédents n'ont pas besoin d'avoir leur gradient calculé (soit parce que on les figes dans un gros modèle ou meme pour les data d'entrée ou les étiquettes par exemple)"

# Step 14 - function_forward_backward_stubs
def function_forward_backward_stubs():
    # TODO: attach forward and backward stubs to Function that raise NotImplementedError
    def forward(self, *args):
        raise NotImplementedError(f"forward not implemented for {type(self)}")

    def backward(self, *args):
        raise NotImplementedError(f"backward not implemented for {type(self)}")
    Function.forward = forward
    Function.backward = backward
    pass

# Step 15 - apply
@classmethod
def apply(cls, *tensors, **kwargs):
    # TODO: build the Function, run forward on the input buffers, wrap in a
    # Tensor, and link out._ctx when a gradient is needed.
    ctx = cls(*tensors)
    #Etape 2

    res = ctx.forward(*[t.lazydata for t in tensors], **kwargs)
    #Etape 3
    out = Tensor(res, requires_grad=ctx.requires_grad)
    #Etape 4
    if ctx.requires_grad :
        out._ctx = ctx
    return(out)


# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Step 16 - Neg
UnaryOps, BinaryOps, ReduceOps, MovementOps = make_op_enums()
class Neg(Function):
    def forward(self, x):
        return x.e(UnaryOps.NEG)
    
    def backward(self, grad_output):
        return grad_output.e(UnaryOps.NEG)

# Step 17 - Relu
class Relu(Function):
    def forward(self, x):
        self.ret = x.e(UnaryOps.RELU)
        return self.ret
    
    def backward(self, grad_output):
        return(LazyBuffer(grad_output._np * (self.ret._np > 0).astype(grad_output.dtype)))

# Step 18 - Log
class Log(Function):
    def forward(self, x):
        self.ret = x
        return x.e(UnaryOps.LOG)
    
    def backward(self, grad_output):
        return(lazybuffer_binary_e(grad_output,BinaryOps.DIV, self.ret))

# Step 19 - Exp
class Exp(Function):
    def forward(self, x):
        self.value = x.e(UnaryOps.EXP)
        return self.value
    
    def backward(self, grad_output):
        return(lazybuffer_binary_e(grad_output,BinaryOps.MUL,self.value ))

# Step 20 - Sqrt
class Sqrt(Function):
    def forward(self, x):
        self.value = x.e(UnaryOps.SQRT)
        return self.value
    
    def backward(self, grad_output):
        denom = lazybuffer_binary_e(LazyBuffer.const(2.0, self.value.shape), BinaryOps.MUL, self.value)
        return lazybuffer_binary_e(grad_output, BinaryOps.DIV, denom)

# Step 21 - Sigmoid
class Sigmoid(Function):
    def forward(self, x):
        self.value = x.e(UnaryOps.SIGMOID)
        return self.value
    
    def backward(self, grad_output):
        other = lazybuffer_binary_e(LazyBuffer.const(1.0, self.value.shape), BinaryOps.SUB, self.value)
        d = lazybuffer_binary_e(self.value, BinaryOps.MUL, other)
        return lazybuffer_binary_e(grad_output, BinaryOps.MUL, d)

# Step 22 - Add
class Add(Function):
    def forward(self, x, y):
        return(lazybuffer_binary_e(x,BinaryOps.ADD,y))
        # TODO: return the elementwise sum of LazyBuffers x and y
        pass

    def backward(self, grad_output):
        return (grad_output if self.needs_input_grad[0] else None,grad_output if self.needs_input_grad[1] else None)

# Step 23 - Sub
class Sub(Function):
    def forward(self, x, y):
        return(lazybuffer_binary_e(x,BinaryOps.SUB,y))

        pass

    def backward(self, grad_output):
        return (grad_output if self.needs_input_grad[0] else None,grad_output.e(UnaryOps.NEG) if self.needs_input_grad[1] else None)
        pass

# Step 24 - Mul
class Mul(Function):    
    def forward(self, x, y):
        self.value = (x,y)
        return(lazybuffer_binary_e(x,BinaryOps.MUL,y))

        pass

    def backward(self, grad_output):
        return (lazybuffer_binary_e(grad_output,BinaryOps.MUL,self.value[1]) if self.needs_input_grad[0] else None,lazybuffer_binary_e(grad_output,BinaryOps.MUL,self.value[0]) if self.needs_input_grad[1] else None)
        # TODO: return gradients for x and y (None where grad is not needed)
        pass

# Step 25 - Div
class Div(Function):    
    def forward(self, x, y):
        self.value = (x,y)
        return(lazybuffer_binary_e(x,BinaryOps.DIV,y))

        pass

    def backward(self, grad_output):
        return (lazybuffer_binary_e(grad_output,BinaryOps.DIV,self.value[1]) if self.needs_input_grad[0] else None,lazybuffer_binary_e(lazybuffer_binary_e(self.value[0],BinaryOps.MUL,grad_output.e(UnaryOps.NEG)),BinaryOps.DIV,lazybuffer_binary_e(self.value[1],BinaryOps.MUL,self.value[1]) if self.needs_input_grad[1] else None))
        # TODO: return gradients for x and y (None where grad is not needed)
        pass

# Step 26 - sum_function_forward
class Sum(Function):
    def forward(self, x, axis):
        # TODO: Reduce x with ReduceOps.SUM over axis (keepdims) and cache shape/axis.
        self.axis = axis
        self.input_shape = x.shape
        return(r(x, ReduceOps.SUM, axis))

# Step 27 - sum_function_backward
def backward(self, grad_output):
    # TODO: broadcast the summed gradient back to the original input shape
    ##en gros grad_output c'est ton grad de sortie dans la regle de la chaine mais faut dcp le mettre au bon format pour pouvoir le transferer au etat precedent ie l'expend
    return(expand(grad_output,self.input_shape))

Sum.backward = backward

# Step 28 - max_function_forward
class Max(Function):
    def forward(self, x, axis):
        # TODO: reduce x with the MAX reduce op along axis and cache for backward
        self.axis = axis
        self.input_shape = x.shape
        self.x = x
        self.ret = r(x, ReduceOps.MAX, axis)
        #va me servir a retrouver le max pour savoir a qui on transmet la dérivée
        return(self.ret)
        pass

# Step 29 - max_function_backward
def backward(self, grad_output):
    # TODO: route grad_output back to the input elements that were the maximum
    ##on va faire un mask pour detecter ou est ce qu'on transmet le gradient ou pas 
    grad = expand(grad_output,self.x.shape)
    max = expand(self.ret,self.x.shape)

    ones = LazyBuffer.const(1.0, self.x.shape)
    is_less = lazybuffer_binary_e(self.x, BinaryOps.CMPLT, max)
    mask = lazybuffer_binary_e(ones, BinaryOps.SUB, is_less)
    #en gros on fait 1 - (x<max)
    max_count = expand(r(mask, ReduceOps.SUM, self.axis), self.x.shape)
    norm_mask = lazybuffer_binary_e(mask, BinaryOps.DIV, max_count)
    ##permet d'avoir le mask qui respecte que la somme des gradient soit egale a celui d'après (pour pas que ca explose si y a plusieurs elements qui valentle max)
    return(lazybuffer_binary_e(grad,BinaryOps.MUL,norm_mask))
    pass


Max.backward = backward

# Step 30 - Reshape
class Reshape(Function):
    def forward(self, x, shape):
        # TODO: cache the input shape and return x reshaped to shape
        self.input_shape = x.shape
        return(reshape(x,shape))
        

    def backward(self, grad_output):
        # TODO: reshape the gradient back to the cached input shape
        return(reshape(grad_output,self.input_shape))

# Step 31 - expand_function_forward
def expand_function_forward(ctx, x, shape):
    # TODO: cache x.shape on ctx, then broadcast x to the target shape
    ctx.input_shape = x.shape
    return(expand(x,shape))

# Step 32 - expand_function_backward
def expand_function_backward(ctx, grad_output):
  # 1. Aligner les dimensions à droite avec des 1 devant
  ndiff = len(grad_output.shape) - len(ctx.input_shape)
  padded_in_shape = (1,) * ndiff + tuple(ctx.input_shape)

  # 2. Repérer les axes qui ont été étirés (de 1 vers > 1)
  axes = tuple(
      i
      for i, (in_dim, out_dim) in enumerate(
          zip(padded_in_shape, grad_output.shape)
      )
      if in_dim == 1 and out_dim > 1
  )

  # 3. Sommer sur ces axes
  if axes:
    grad_output = r(grad_output, ReduceOps.SUM, axis=axes)

  # 4. Redonner exactement la forme d'origine
  return reshape(grad_output, ctx.input_shape)

# Step 33 - permute_function_forward_backward
def permute_function_forward_backward():
    # TODO: return (forward, backward); forward reorders axes, backward inverts the order
    def forward(ctx, x, order):
        ctx.order = order
        return(permute(x,order))
    def backward(ctx,grad_output):
        return(permute(grad_output,argsort(ctx.order)))
    return(forward,backward)

# Step 34 - Tensor
class Tensor:
    def __init__(self, data, requires_grad=False,_ctx = None):
        # TODO: wrap data in a LazyBuffer and store grad/ctx bookkeeping
        if isinstance(data, LazyBuffer):
            self.lazydata = data
        else :
            self.lazydata = LazyBuffer(np.array(data,dtype = np.float64))
        self.requires_grad = requires_grad
        self.grad = None
        self._ctx = _ctx
        pass

    @property
    def data(self):
        return(self.lazydata)
        # TODO: return the underlying LazyBuffer

        

    @data.setter
    def data(self, value):
        # TODO: replace the underlying LazyBuffer
        self.lazydata = value
        return(self.lazydata)
        

    @property
    def shape(self):
        return(self.lazydata.shape)

        

    @property
    def dtype(self):
        return(self.lazydata.dtype)
        

    def numpy(self):
        return(self.lazydata._np)

# Step 35 - tensor_from_data
def tensor_from_data(data, requires_grad=False):
    # TODO: wrap a number, list, or numpy array in a LazyBuffer held by a Tensor
    return(Tensor(data,requires_grad))

# Step 36 - tensor_creation_helpers
def tensor_creation_helpers():
    # TODO: return (zeros_fn, ones_fn, full_fn) building constant-filled Tensors
    def zeros_fn(shape):
        return(Tensor(np.zeros(shape)))
    def ones_fn(shape):
        return(Tensor(np.ones(shape)))
    def full_fn(shape,value):
        return(Tensor(value * np.ones(shape)))
    return(zeros_fn, ones_fn, full_fn)
    pass

# Step 37 - tensor_randn
def tensor_randn(shape, seed=None, requires_grad=False):
    rng = np.random.default_rng(seed)
    u = rng.normal(0,1,shape)
    return Tensor(u,requires_grad = requires_grad)

# Step 38 - build_topological_order
def build_topological_order(tensor):
    # TODO: DFS over each node's _ctx.parents, append a node after its parents
    # ok parcours en profondeur
    visited = set()
    order = []
    def dfs(node):
        if node in visited:
            return(None)
        visited.add(node)
        if node._ctx != None :
            for parent in node._ctx.parents:
                dfs(parent)
        order.append(node)
    dfs(tensor)
    return(order)
    pass

# Step 39 - tensor_backward
def tensor_backward(root):
  if root.grad is None:
    root.grad = Tensor(np.ones(root.shape, dtype=np.float32))

  for t in reversed(build_topological_order(root)):
    if t._ctx is None or t.grad is None:
      continue

    grads = t._ctx.backward(t.grad.lazydata)
    #calcule le gradient pour les parents du noeud t
    if not isinstance(grads, (tuple, list)):
      grads = (grads,)
    #met le gradient sous forme de tuple si il ne l'etait pas deja 

    for parent, g in zip(t._ctx.parents, grads):
      if not parent.requires_grad or g is None:
        continue
        #si on a pas besoin de gradient pour ce parent ou qu'on est dans une branche morte on avance
      if parent.grad is None:
        #si on avait pas encore de gradient pour le parents (ie on est sur la premiere branche qui relie a lui)
        parent.grad = Tensor(g)
      else:
        #si c'est pas la premiere branche qui relie a ce gradient alors on ajoute juste au gradient deja present le nouveau gradient qui vient de cette branche
        parent.grad = Tensor(
            LazyBuffer(parent.grad.lazydata._np + g._np)
        )

# Step 40 - bind_unary_tensor_methods
def bind_unary_tensor_methods():
  return {
      'neg': lambda x: Neg.apply(x),
      'relu': lambda x: Relu.apply(x),
      'log': lambda x: Log.apply(x),
      'exp': lambda x: Exp.apply(x),
      'sqrt': lambda x: Sqrt.apply(x),
      'sigmoid': lambda x: Sigmoid.apply(x),
  }

# Step 41 - broadcasted
class Expand(Function):
    forward = expand_function_forward
    backward = expand_function_backward
def broadcasted(x, y):
    # TODO: align two tensors to one common shape so an elementwise op can run
    if len(x.shape) != len(y.shape):
        ndims = max(len(x.shape),len(y.shape))
        x_shape = (1,) * (ndims - len(x.shape)) + tuple(x.shape)
        y_shape = (1,) * (ndims - len(y.shape)) + tuple(y.shape)
        if x_shape != x.shape :
            x = Reshape.apply(x,shape = x_shape)
        if y_shape != y.shape :
            y = Reshape.apply(y,shape = y_shape)
        #on met la shape de tout le monde a la meme dimension
    target = []
    for (dx,dy) in zip(x.shape,y.shape) :
        if dx == dy :
            target.append(dx)
        elif dx == 1 or dy == 1:
            target.append(max(dx,dy))
        else :
            raise ValueError(f"Shapes {x.shape} and {y.shape} cannot be broadcast")
    target = tuple(target)
    if x.shape != target :
        x = Expand.apply(x,shape = target)
    if y.shape != target :
        y = Expand.apply(y,shape = target)
    return(x,y)

# Step 42 - bind_binary_tensor_methods
def bind_binary_tensor_methods():
    # TODO: attach broadcasting add/sub/mul/div methods onto the Tensor class
    def f(operation):

        def fn(self, other):
            if not isinstance(other, Tensor):
                other = Tensor(other)
            x, y = broadcasted(self, other)
            return operation.apply(x, y)
    
        return(fn)

    for name, operation in [('add', Add),('sub', Sub),('mul', Mul),('div', Div)]:
        method = f(operation)
        setattr(Tensor, name, method)
        if name == 'div':
            dunder = '__truediv__'
        else :
            dunder = f'__{name}__'
        setattr(Tensor, dunder, method)
        ## cest comme faire : Tensor.name = method et  Tensor.f"__{name}__" = method juste on peut pas faire juste ca en python

# Step 43 - bind_movement_tensor_methods
def bind_movement_tensor_methods():
    # TODO: return reshape/expand/permute methods that call function_apply on movement Functions
    class Expand(Function):
        forward = expand_function_forward
        backward = expand_function_backward
    class Permute(Function) :
        forward,backward = permute_function_forward_backward()

    def _expand(self,*args):
        if len(args) == 1:
            shape = args[0]
        else :
            shape = args
        return(Expand.apply(self,shape = shape))
    def _reshape(self,*args):
        if len(args) == 1:
            shape = args[0]
        else :
            shape = args
        return(Reshape.apply(self,shape = shape))
    def _permute(self,*args):
        if len(args) == 1:
            order = args[0]
        else :
            order = args
        return(Permute.apply(self,order = order))
    
    return({'reshape' : _reshape , 'expand' : _expand, 'permute' : _permute})

# Step 44 - bind_reduce_tensor_methods
def bind_reduce_tensor_methods():
    # TODO: attach sum and max reduction methods to the Tensor class
    def f(operation):

        def fn(self,axis = None,keepdim = False):  
            if axis == None:
                axis = tuple(range(len(self.shape)))
            elif type(axis) == int:
                axis = (axis,)
            else :
                axis = tuple(axis)
            axis = tuple(a + len(self.shape) if a < 0 else a for a in axis)  
            out = operation.apply(self,axis = axis)    
            if keepdim :
                return(out)
            new_shape = tuple(s for i, s in enumerate(out.shape) if i not in axis)
            ##si keepdim == False alors on renvoie un truc shape (n,) au lieu de (n,1)
            return(Reshape.apply(out, shape=new_shape))
    
        return(fn)

    for name, operation in [('sum', Sum),('max', Max)]:
        method = f(operation)
        setattr(Tensor, name, method)
        



    
    pass

# Step 45 - tensor_mean
def tensor_mean(x, axis=None, keepdim=False):
    # TODO: sum x over axis then divide by the number of reduced elements
    if not hasattr(Tensor, "sum"):
        bind_reduce_tensor_methods()
    if not hasattr(Tensor, "mul"):
        bind_binary_tensor_methods()
    u = x.sum(axis = axis, keepdim = keepdim)
    count = prod(x.shape) // prod(u.shape) 
    ##donne le nombre d'élément sur lequel on a sommé 
    return(u.mul(1.0/count))
    pass

# Step 46 - tensor_transpose
def tensor_transpose(x, ax1=-2, ax2=-1):
    # TODO: swap axes ax1 and ax2 of tensor x using a permutation
    if ax1 < 0:
        ax1 = len(x.shape) + ax1
    if  ax2 < 0 :
        ax2 = len(x.shape) + ax2
    
    order = [i for i in range(len(x.shape))]
    order[ax1],order[ax2] = ax2,ax1
    order = tuple(order)

    return(x.permute(order))
    pass

# Step 47 - tensor_matmul_2d
if not hasattr(Tensor, "neg") and "bind_unary_tensor_methods" in globals():
  bind_unary_tensor_methods()

if not hasattr(Tensor, "add") and "bind_binary_tensor_methods" in globals():
  bind_binary_tensor_methods()

if not hasattr(Tensor, "reshape") and "bind_movement_tensor_methods" in globals():
  for name, fn in bind_movement_tensor_methods().items():
    setattr(Tensor, name, fn)

if not hasattr(Tensor, "sum") and "bind_reduce_tensor_methods" in globals():
  bind_reduce_tensor_methods()
def tensor_matmul_2d(a, b):
    # TODO: Compute a 2D matrix product using reshape, expand, mul, and sum.
    ##ok dcp on fait un truc sur trois axes, puis on somme sur la dimension commune du milieu
    ##repense a ce que c'est le pmat : ab[i,j] = sum(a[i,k]b[k,j]) d'où en décomposant c'est la somme sur la dimension commune a A et B des éléments produits  entre eux a[i,k] b[k,j]
    (m,k) = a.shape
    (K,n) = b.shape
    a = a.reshape((m,k,1))
    b = b.reshape((1,K,n))
    if k == K :
        a = a.expand((m,k,n))
        b = b.expand((m,k,n))
        u = a.mul(b)
        out = u.sum(axis = 1)
    return(out)
    
    pass

# Step 48 - tensor_softmax
if not hasattr(Tensor, "exp"):
    Tensor.exp = lambda self: Exp.apply(self) # ou tensor_exp
def tensor_softmax(x, axis=-1):
    # TODO: turn logits into a probability distribution along the given axis
    if not isinstance(x, Tensor):
        x = tensor_from_data(x)
    shifted = x.sub(x.max(axis=axis, keepdim=True))
    ##faut faire la somme sur cet axe puis diviser par cette somme
    exps = shifted.exp()
    denom = exps.sum(axis=axis, keepdim=True)
    return(exps.div(denom))

# Step 49 - tensor_log_softmax
if not hasattr(Tensor, "log"):
    Tensor.log = lambda self: Log.apply(self) # ou tensor_exp

def tensor_log_softmax(x, axis=-1):
    # TODO: compute the log of the softmax of x along axis, numerically stable
    shifted = x.sub(x.max(axis=axis, keepdim=True))
    return(shifted.sub(shifted.exp().sum(axis=axis, keepdim=True).log()))
    pass

# Step 50 - sparse_categorical_cross_entropy
def sparse_categorical_cross_entropy(logits, labels):
    # TODO: mean negative log-probability of the correct class for each sample
    # faut faire la moyenne des erreur
    if not isinstance(logits, Tensor): 
        logits = tensor_from_data(logits)
    log = tensor_log_softmax(logits, axis=-1)
    ##on fait la somme sur le dernier axe
    #on doit mainenant faire un mask pour extraire juste la bonne colonne (celle lié a la vraie etiquette)
    Y = np.zeros(log.shape)
    for i in range(log.shape[0]):
        Y[i,labels[i]] = -1
    Y = tensor_from_data(Y)
    R = log.mul(Y)
    R = R.sum(axis = -1)
    R = tensor_mean(R)
    return(R)

# Step 51 - Linear
class Linear:
    # TODO: build randn weight [in,out] and bias [out], call computes x @ W + b
    def __init__(self, in_features, out_features, seed=None):
        rng = np.random.default_rng(seed)
        self.weight = tensor_from_data(rng.standard_normal((in_features,out_features)))
        self.bias = tensor_from_data(rng.standard_normal(out_features))
        self.weight.requires_grad = True
        self.bias.requires_grad = True
        pass

    def __call__(self, x):
        A = tensor_matmul_2d(x,self.weight)
        A = A.add(self.bias)
        return(A)
        pass

    def parameters(self):
        L = [self.weight,self.bias]
        return(L)
        pass

# Step 52 - MLP
if not hasattr(Tensor, "relu"):
  for name, fn in bind_unary_tensor_methods().items():
    setattr(Tensor, name, fn)
class MLP:
    """Two-layer MLP: Linear -> relu -> Linear."""
    def __init__(self, in_features, hidden, out_features, seed=None):
        # TODO: build two Linear layers (in->hidden, hidden->out)
        self.first = Linear(in_features = in_features,out_features = hidden, seed = seed)
        self.second = Linear(in_features = hidden,out_features = out_features,seed = seed + 1)
        pass

    def __call__(self, x):
        # TODO: apply first layer, relu, then second layer
        x = self.first(x)
        x = x.relu()
        return(self.second(x))

    def parameters(self):
        return self.first.parameters() + self.second.parameters()

# Step 53 - sgd_step
def sgd_step(parameters, learning_rate):
    for p in parameters:
        if p.grad is None:
            continue
        grad_np = p.grad.numpy() if isinstance(p.grad, Tensor) else np.asarray(p.grad)
        p.data._np -= learning_rate * grad_np
    return None

# Step 54 - zero_grad
def zero_grad(parameters):
    # TODO: reset each parameter's .grad to None before the next backward pass
    for i in parameters:
        i.grad = None
    pass

# Step 55 - make_toy_digit_dataset
def make_toy_digit_dataset(num_samples, seed=0):
    # TODO: build N noisy samples around three flattened 3x3 digit prototypes
    rd = np.random.RandomState(seed)
    prototypes = np.array([[0, 1, 0, 1, 0, 1, 0, 1, 0],[1, 1, 1, 0, 1, 0, 1, 1, 1],[1, 0, 1, 1, 1, 1, 1, 0, 1]],dtype = np.float32)
    y = rd.randint(0,3, size = num_samples).astype(np.int64)
    X = rd.randn(num_samples,9) * 0.1
    X = (prototypes[y] + X).astype(np.float32)
    return(X,y)
    pass

# Step 56 - accuracy
def accuracy(logits, labels):
    # TODO: fraction of rows whose argmax over the class axis equals the label
    logits_np = logits.numpy() if isinstance(logits, Tensor) else np.asarray(logits)
    labels_np = labels.numpy() if isinstance(labels, Tensor) else np.asarray(labels)
    U = logits_np.argmax(axis = -1)
    return float(np.mean(U == labels_np))

# Step 57 - train_mlp
def train_mlp(X, y, epochs=50, learning_rate=0.1, hidden=16, seed=0):
    X_tensor = tensor_from_data(X)
    out_features = int(np.max(y)) + 1
    model = MLP(in_features=X_tensor.shape[1], hidden=hidden, out_features=out_features, seed=seed)
    LL = []
    for _ in range(epochs):
        zero_grad(model.parameters())
        lo = model(X_tensor)
        L = sparse_categorical_cross_entropy(lo, y)
        LL.append(float(L.lazydata._np))
        tensor_backward(L)
        sgd_step(model.parameters(), learning_rate)
    return (model, LL)

# Step 58 - evaluate_mlp
def evaluate_mlp(model, X_test, y_test):
    # TODO: Run the model on X_test and return its classification accuracy
    Xtest_tensor = tensor_from_data(X_test)
    logits = model(Xtest_tensor)
    return(accuracy(logits,y_test))

