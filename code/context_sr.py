import argparse, hashlib, json, math, os, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
import torch
from torch import nn

# ----------------------------
# CLI
# ----------------------------
p = argparse.ArgumentParser(description='Single-method NQS training and context-space SR. Use run_experiment.py for the guided three-method workflow.')
p.add_argument('--Lx', type=int, default=3)
p.add_argument('--Ly', type=int, default=2)
p.add_argument('--t-steps', type=int, default=21)
p.add_argument('--t-max', type=float, default=0.5)
p.add_argument('--d-model', type=int, default=16)
p.add_argument('--num-heads', type=int, default=4)
p.add_argument('--num-layers', type=int, default=2)
p.add_argument('--ctx-tokens', type=int, default=2)
p.add_argument('--train-protocols', type=int, default=4)
p.add_argument('--test-protocols', type=int, default=3)
p.add_argument('--steps', type=int, default=1500)
p.add_argument('--checkpoint-every', type=int, default=0,
               help='Save an atomic optimizer checkpoint every this many updates; 0 disables it.')
p.add_argument('--resume-training', type=str, default=None,
               help='Resume model, contexts, optimizer, best fit, history, and RNG from a training checkpoint.')
p.add_argument('--context-batch-size', type=int, default=0,
               help='Microbatch the training contexts to bound exact-state memory; 0 uses one full batch.')
p.add_argument('--train-sample-count', type=int, default=0,
               help='Uniformly sample this many basis states per fit update; 0 uses the full basis.')
p.add_argument('--sr-sample-count', type=int, default=0,
               help='Uniformly sample this many basis states for SR updates; 0 uses the full basis.')
p.add_argument('--sr-start-time', type=float, default=0.0,
               help='Replay a learned training-context path through this time, then evolve with SR.')
p.add_argument('--skip-rollout', action='store_true',
               help='Save training-fit results without running SR rollouts.')
p.add_argument('--resume-rollouts', action='store_true',
               help='Save each completed test atomically and reuse matching tests after an interruption.')
p.add_argument('--fit-mode', choices=['trajectory','anchor','neighborhood_walk'], default='trajectory',
               help='trajectory fits time-dependent targets; anchor fits the initial state; neighborhood_walk fits a bounded context path around M0.')
p.add_argument('--fit-t-max', type=float, default=0.05,
               help='Pretraining horizon, capped at --t-max; independent of the SR rollout horizon.')
p.add_argument('--training-target-method', choices=['first_order_initial','exact_trajectory'],
               default='first_order_initial',
               help='Use first-order targets at the initial Hamiltonian or exact time-dependent trajectories.')
p.add_argument('--ctx-local-weight', type=float, default=1e-2,
               help='Weight of mean((M-M0)^2) during neighborhood_walk fitting.')
p.add_argument('--neighborhood-radius', type=float, default=0.5,
               help='Maximum Frobenius norm ||M-M0|| for each context in neighborhood_walk fitting.')
p.add_argument('--lr', type=float, default=2e-3)
p.add_argument('--smooth-weight', type=float, default=1e-3)
p.add_argument('--ctx-l2-weight', type=float, default=0.0)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--n-modes', type=int, default=3)
p.add_argument('--field-seed', type=int, default=1234)
p.add_argument('--test-field-seed', type=int, default=4321)
p.add_argument('--test-family', choices=['random','ood','stress'], default='random')
p.add_argument('--sr-reg', type=float, default=1e-5)
p.add_argument('--sr-rcond', type=float, default=1e-8)
p.add_argument('--sr-optimizer-steps', type=int, default=0,
               help='After each SR proposal, take exactly this many context-only Adam updates against the local evolved state; 0 keeps direct SR.')
p.add_argument('--sr-optimizer-lr', type=float, default=2e-3)
p.add_argument('--sr-optimizer-checkpoint-every', type=int, default=500,
               help='Checkpoint the in-progress context optimizer every this many updates; 0 saves only completed intervals.')
p.add_argument('--integrator', choices=['euler','heun'], default='heun')
p.add_argument('--out', type=str, default='/mnt/data/context_sr_run')
p.add_argument('--save-model', action='store_true')
p.add_argument('--load-model', type=str, default=None)
p.add_argument('--dtype', choices=['float32','float64'], default='float64')
p.add_argument(
    "--hard-initial-anchor",
    action="store_true",
    help="Force psi(M0) to equal the uniform initial state",
)
p.add_argument('--print-every', type=int, default=100)
args = p.parse_args()
if args.checkpoint_every < 0:
    p.error('--checkpoint-every must be nonnegative.')
if args.resume_training and args.load_model:
    p.error('--resume-training and --load-model are mutually exclusive.')
if args.t_steps < 2:
    p.error('--t-steps must be at least 2.')
if not math.isfinite(args.t_max) or args.t_max <= 0:
    p.error('--t-max must be finite and positive.')
if not math.isfinite(args.sr_start_time) or not 0 <= args.sr_start_time < args.t_max:
    p.error('--sr-start-time must be finite and satisfy 0 <= time < --t-max.')
if not math.isfinite(args.fit_t_max) or args.fit_t_max <= 0:
    p.error('--fit-t-max must be finite and positive.')
if (not args.load_model and args.fit_mode != 'anchor'
        and args.sr_start_time > min(args.fit_t_max,args.t_max)+1e-12):
    p.error('Learned-path warmup requires --fit-t-max to cover --sr-start-time.')
if (args.training_target_method == 'exact_trajectory'
        and min(args.fit_t_max,args.t_max) < args.t_max-1e-12):
    p.error('--training-target-method exact_trajectory requires --fit-t-max to cover --t-max.')
if not math.isfinite(args.ctx_local_weight) or args.ctx_local_weight < 0:
    p.error('--ctx-local-weight must be finite and nonnegative.')
if not math.isfinite(args.neighborhood_radius) or args.neighborhood_radius <= 0:
    p.error('--neighborhood-radius must be finite and positive.')
if args.context_batch_size < 0:
    p.error('--context-batch-size must be nonnegative.')
if args.train_sample_count < 0:
    p.error('--train-sample-count must be nonnegative.')
if args.sr_sample_count < 0:
    p.error('--sr-sample-count must be nonnegative.')
if args.sr_optimizer_steps < 0 or args.sr_optimizer_checkpoint_every < 0:
    p.error('SR optimizer update and checkpoint counts must be nonnegative.')
if not math.isfinite(args.sr_optimizer_lr) or args.sr_optimizer_lr <= 0:
    p.error('--sr-optimizer-lr must be finite and positive.')
if args.sr_optimizer_steps and not args.load_model:
    p.error('Context-only SR optimization requires --load-model; pretrained decoder weights remain frozen.')
if args.sr_optimizer_steps and args.sr_sample_count:
    p.error('Context-only local optimization currently requires full-basis SR (--sr-sample-count 0).')

thread_limit=max(1,int(os.environ.get('TORCH_NUM_THREADS',min(9,os.cpu_count() or 1))))
torch.set_num_threads(thread_limit)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
DT = args.t_max/(args.t_steps-1)
N = args.Lx*args.Ly
DIM = 2**N
JZZ = 1.0
DTYPE = torch.float64 if args.dtype=='float64' else torch.float32
CDTYPE = torch.complex128 if DTYPE==torch.float64 else torch.complex64
OUT = Path(args.out).resolve(); OUT.mkdir(parents=True, exist_ok=True)
PLOT_DIR = OUT / 'plots'; PLOT_DIR.mkdir(parents=True, exist_ok=True)
print(f'Output directory: {OUT}')
print(f'Plot directory:    {PLOT_DIR}')

# ----------------------------
# Lattice and Hamiltonian
# ----------------------------
def bonds(Lx,Ly):
    out=[]
    def idx(x,y): return y*Lx+x
    for y in range(Ly):
        for x in range(Lx):
            if x+1<Lx: out.append((idx(x,y),idx(x+1,y)))
            if y+1<Ly: out.append((idx(x,y),idx(x,y+1)))
    return out
BONDS=bonds(args.Lx,args.Ly)
idx_np=np.arange(DIM,dtype=np.int64)
ZZ=np.zeros(DIM); ZSUM=np.zeros(DIM)
for i,j in BONDS:
    zi=1-2*((idx_np>>i)&1); zj=1-2*((idx_np>>j)&1); ZZ += zi*zj
for i in range(N): ZSUM += 1-2*((idx_np>>i)&1)
rows=[]; cols=[]
for i in range(N):
    rows.append(idx_np); cols.append(idx_np^(1<<i))
rows=np.concatenate(rows); cols=np.concatenate(cols)
XSUM=sp.coo_matrix((np.ones_like(rows,dtype=float),(rows,cols)),shape=(DIM,DIM)).tocsr()

def H_sparse(hx,hz):
    return sp.diags(-JZZ*ZZ-hz*ZSUM,format='csr') - hx*XSUM

def evolve_step(psi,hx,hz,dt=DT):
    out=expm_multiply((-1j*dt)*H_sparse(float(hx),float(hz)),np.asarray(psi,np.complex128))
    return out/np.linalg.norm(out)

def initial_state():
    return np.ones(DIM,dtype=np.complex128)/math.sqrt(DIM)

def trajectories(fields,times=None):
    times=np.linspace(0,args.t_max,fields.shape[1]) if times is None else np.asarray(times)
    all_states=[]
    for f in fields:
        psi=initial_state(); states=[psi.copy()]
        for t in range(len(times)-1):
            hx=.5*(f[t,0]+f[t+1,0]); hz=.5*(f[t,1]+f[t+1,1])
            psi=evolve_step(psi,hx,hz,dt=times[t+1]-times[t]); states.append(psi.copy())
        all_states.append(np.stack(states))
    return np.stack(all_states)


def first_order_training_states(fields, times):
    """Normalized (I - i*t*H(0))|psi0> targets, expanded about t=0.

    The derivative is evaluated once at each protocol's initial Hamiltonian.
    Each time is measured from the same initial state; no exact propagation
    or repeated Euler steps are used. For smooth time-dependent fields this
    is the first-order Taylor expansion of the Schrodinger solution.
    """
    times = np.asarray(times, dtype=np.float64)
    psi0 = initial_state()
    all_states = []
    for f in fields:
        hpsi0 = H_sparse(float(f[0, 0]), float(f[0, 1])) @ psi0
        states = psi0[None, :] - 1j * times[:, None] * hpsi0[None, :]
        states /= np.linalg.norm(states, axis=1, keepdims=True)
        all_states.append(states)
    return np.stack(all_states)


def gen_stress_fields(n_protocols):
    t=np.linspace(0,args.t_max,args.t_steps)
    out=[]
    amps=[0.2,0.5,0.8,1.1,1.4,1.8]
    for i in range(n_protocols):
        A=amps[i%len(amps)]
        hx=1.0 + A*np.exp(-0.5*((t-0.5*args.t_max)/(0.10*args.t_max))**2)
        hz=0.04*np.ones_like(t)
        out.append(np.stack([hx,hz],axis=-1))
    return np.stack(out)

def gen_ood_fields(n_protocols):
    t=np.linspace(0,args.t_max,args.t_steps)
    out=[]
    # Deliberately qualitatively different from the Fourier-series training family.
    candidates=[]
    # Gaussian pulse in transverse field + weak longitudinal offset.
    hx=1.0 + 0.55*np.exp(-0.5*((t-0.52*args.t_max)/(0.12*args.t_max))**2)
    hz=0.035*np.ones_like(t)
    candidates.append(np.stack([hx,hz],axis=-1))
    # Smooth tanh ramp crossing a broad range.
    hx=0.75 + 0.50*(0.5*(1+np.tanh((t-0.48*args.t_max)/(0.08*args.t_max))))
    hz=0.04*np.tanh((t-0.50*args.t_max)/(0.11*args.t_max))
    candidates.append(np.stack([hx,hz],axis=-1))
    # Chirped drive, absent from the fixed-harmonic training family.
    tau=t/max(args.t_max,1e-12)
    hx=1.0 + 0.30*np.sin(2*np.pi*(0.7*tau+2.3*tau**2))
    hz=0.06*np.sin(2*np.pi*(0.4*tau+1.4*tau**2)+0.7)
    candidates.append(np.stack([hx,hz],axis=-1))
    # Narrower Gaussian + sign-changing longitudinal pulse.
    hx=1.0 - 0.45*np.exp(-0.5*((t-0.35*args.t_max)/(0.07*args.t_max))**2)
    hz=0.08*np.exp(-0.5*((t-0.70*args.t_max)/(0.10*args.t_max))**2)-0.03
    candidates.append(np.stack([hx,hz],axis=-1))
    for i in range(n_protocols): out.append(candidates[i%len(candidates)])
    return np.stack(out)

def gen_fields(seed,n_protocols):
    rg=np.random.default_rng(seed)
    t=np.linspace(0,args.t_max,args.t_steps)
    fields=[]
    for _ in range(n_protocols):
        hx0=rg.uniform(.9,1.1); hz0=rg.uniform(-.05,.05)
        hx=np.full_like(t,hx0); hz=np.full_like(t,hz0)
        for k in range(1,args.n_modes+1):
            # Smooth, bandwidth-controlled family.
            w=2*np.pi*k/args.t_max
            hx += rg.uniform(-.35,.35)/(k**1.5)*np.sin(w*t+rg.uniform(0,2*np.pi))
            hz += rg.uniform(-.08,.08)/(k**1.5)*np.sin(w*t+rg.uniform(0,2*np.pi))
        fields.append(np.stack([hx,hz],axis=-1))
    return np.stack(fields)

# Basis bitstrings, least-significant bit = site 0.
ALL_BITS=np.stack([((idx_np>>i)&1) for i in range(N)],axis=1).astype(np.int64)
ALL_BITS_T=torch.tensor(ALL_BITS,dtype=torch.long)

# ----------------------------
# Context-conditioned autoregressive transformer
# ----------------------------
class Block(nn.Module):
    def __init__(self,d,h):
        super().__init__()
        self.ln1=nn.LayerNorm(d,dtype=DTYPE); self.ln2=nn.LayerNorm(d,dtype=DTYPE); self.ln3=nn.LayerNorm(d,dtype=DTYPE)
        self.sa=nn.MultiheadAttention(d,h,batch_first=True,dtype=DTYPE)
        self.ca=nn.MultiheadAttention(d,h,batch_first=True,dtype=DTYPE)
        self.ff=nn.Sequential(nn.Linear(d,4*d,dtype=DTYPE),nn.GELU(),nn.Linear(4*d,d,dtype=DTYPE))
    def forward(self,x,ctx,mask):
        y=self.ln1(x); y,_=self.sa(y,y,y,attn_mask=mask,need_weights=False); x=x+y
        y=self.ln2(x); y,_=self.ca(y,ctx,ctx,need_weights=False); x=x+y
        y=self.ln3(x); x=x+self.ff(y)
        return x

class ContextNQS(nn.Module):
    def __init__(self):
        super().__init__(); d=args.d_model
        self.spin=nn.Embedding(2,d,dtype=DTYPE); self.pos=nn.Parameter(torch.randn(N,d,dtype=DTYPE)*.02)
        self.start=nn.Parameter(torch.randn(1,1,d,dtype=DTYPE)*.02)
        self.blocks=nn.ModuleList([Block(d,args.num_heads) for _ in range(args.num_layers)])
        self.lnf=nn.LayerNorm(d,dtype=DTYPE); self.amp=nn.Linear(d,2,dtype=DTYPE); self.phase=nn.Linear(d,2,dtype=DTYPE)
        nn.init.normal_(self.phase.weight,std=.02); nn.init.zeros_(self.phase.bias)
        # fixed M0 with row norm sqrt(d)
        m0=torch.randn(args.ctx_tokens,d,dtype=DTYPE)
        m0=m0/torch.linalg.vector_norm(m0,dim=-1,keepdim=True)*math.sqrt(d)
        self.register_buffer('m0',m0)
    def _raw_heads(self, bits, ctx):
        B = bits.shape[0]
        d = args.d_model

        if ctx.ndim == 2:
            ctx = ctx.unsqueeze(0).expand(B, -1, -1)

        start = self.start.expand(B, -1, -1) + self.pos[0:1].unsqueeze(0)

        if N > 1:
            prev = self.spin(bits[:, :-1]) + self.pos[1:].unsqueeze(0)
            x = torch.cat([start, prev], dim=1)
        else:
            x = start

        mask = torch.triu(
            torch.ones(
                N,
                N,
                dtype=torch.bool,
                device=bits.device,
            ),
            diagonal=1,
        )

        for block in self.blocks:
            x = block(x, ctx, mask)

        h = self.lnf(x)

        raw_logits = self.amp(h)
        raw_phase = self.phase(h)

        return raw_logits, raw_phase


    def forward_logpsi(self, bits, ctx):
        B = bits.shape[0]

        raw_logits, raw_phase = self._raw_heads(bits, ctx)

        if args.hard_initial_anchor:
            m0 = self.m0.to(
                device=bits.device,
                dtype=raw_logits.dtype,
            )
            m0 = m0.unsqueeze(0).expand(B, -1, -1)

            initial_logits, initial_phase = self._raw_heads(bits, m0)

            # Force both outputs to vanish at ctx = M0.
            raw_logits = raw_logits - initial_logits
            raw_phase = raw_phase - initial_phase

        logp = torch.log_softmax(raw_logits, dim=-1)

        one_hot = torch.nn.functional.one_hot(
            bits,
            num_classes=2,
        ).to(logp.dtype)

        logamp = 0.5 * torch.sum(
            logp * one_hot,
            dim=(-1, -2),
        )

        phase = torch.sum(
            raw_phase * one_hot,
            dim=(-1, -2),
        )

        return torch.complex(logamp, phase)

# ----------------------------
# Training utilities
# ----------------------------
def restore_training(model,opt,contexts,kind):
    if not args.resume_training:
        return 0,[],(1e9,None) if contexts is None else (1e9,None,None)
    checkpoint=torch.load(args.resume_training,map_location='cpu',weights_only=False)
    if checkpoint['kind'] != kind:
        raise ValueError('Training checkpoint belongs to a different fitting method.')
    for key in ('Lx','Ly','d_model','num_heads','num_layers','ctx_tokens','t_steps','t_max',
                'fit_t_max','training_target_method','fit_mode','train_protocols','dtype','seed',
                'field_seed','n_modes','lr','smooth_weight','ctx_l2_weight','ctx_local_weight',
                'neighborhood_radius','train_sample_count','hard_initial_anchor'):
        if checkpoint['config'][key] != getattr(args,key):
            raise ValueError(f'Training checkpoint configuration differs for {key}.')
    if checkpoint['completed'] > args.steps:
        raise ValueError('Training checkpoint has more updates than --steps.')
    model.load_state_dict(checkpoint['model'])
    if contexts is not None:
        with torch.no_grad(): contexts.copy_(checkpoint['contexts'])
    opt.load_state_dict(checkpoint['optimizer'])
    torch.set_rng_state(checkpoint['torch_rng'])
    np.random.set_state(checkpoint['numpy_rng'])
    print(f'Resumed {kind} at update {checkpoint["completed"]}/{args.steps}',flush=True)
    return checkpoint['completed'],list(checkpoint['history']),checkpoint['best']


def save_training(model,opt,contexts,kind,best,hist,completed):
    if not args.checkpoint_every or (completed%args.checkpoint_every and completed != args.steps):
        return
    temporary=OUT/'training_checkpoint.tmp'
    torch.save(dict(kind=kind,config=vars(args),completed=completed,model=model.state_dict(),
                    optimizer=opt.state_dict(),contexts=None if contexts is None else contexts.detach(),
                    history=hist,best=best,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state()),temporary)
    temporary.replace(OUT/'training_checkpoint.pt')


def state_batch(model,ctx,bits=None,normalize=True):
    # ctx: (Q,C,D), return (Q,number_of_basis_states)
    Q=ctx.shape[0]
    bits=ALL_BITS_T if bits is None else bits
    nbits=bits.shape[0]
    bits_big=bits.repeat(Q,1)
    ctx_big=ctx[:,None,:,:].expand(Q,nbits,args.ctx_tokens,args.d_model).reshape(Q*nbits,args.ctx_tokens,args.d_model)
    lp=model.forward_logpsi(bits_big,ctx_big).reshape(Q,nbits)
    psi=torch.exp(lp)
    # AR amplitude is normalized in theory; normalize to remove tiny roundoff/model bugs.
    if normalize:
        psi=psi/torch.linalg.vector_norm(psi,dim=1,keepdim=True)
    return psi


def state_batch_full(model,ctx):
    """Evaluate and normalize states over the full basis in bounded chunks."""
    chunk_size=64 if args.Ly>=4 and args.d_model>=32 else 128
    parts=[
        state_batch(model,ctx,bits=ALL_BITS_T[start:start+chunk_size],normalize=False)
        for start in range(0,DIM,chunk_size)
    ]
    psi=torch.cat(parts,dim=1)
    return psi/torch.linalg.vector_norm(psi,dim=1,keepdim=True)


def fit_anchor_only(model):
    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    target=torch.tensor(initial_state(),dtype=CDTYPE)
    chunk_size=64 if args.Ly>=4 and args.d_model>=32 else 128
    start_step,hist,best=restore_training(model,opt,None,'anchor')
    for step in range(start_step,args.steps):
        opt.zero_grad(set_to_none=True)
        overlap=torch.zeros((),dtype=CDTYPE)
        norm2=torch.zeros((),dtype=DTYPE)
        with torch.no_grad():
            for start in range(0,DIM,chunk_size):
                end=min(start+chunk_size,DIM)
                bits=ALL_BITS_T[start:end]
                psi=torch.exp(model.forward_logpsi(bits,model.m0))
                overlap+=torch.sum(torch.conj(target[start:end])*psi)
                norm2+=torch.sum(torch.abs(psi)**2)
        fid=torch.abs(overlap)**2/norm2.clamp_min(torch.finfo(DTYPE).tiny)
        # Accumulate the exact gradient of 1-|<target|psi>|^2/||psi||^2
        # over basis chunks, avoiding a full-Hilbert autograd graph.
        for start in range(0,DIM,chunk_size):
            end=min(start+chunk_size,DIM)
            bits=ALL_BITS_T[start:end]
            psi=torch.exp(model.forward_logpsi(bits,model.m0))
            local_overlap=torch.sum(torch.conj(target[start:end])*psi)
            local_norm2=torch.sum(torch.abs(psi)**2)
            grad_piece=(
                -2*torch.real(torch.conj(overlap)*local_overlap)/norm2
                +torch.abs(overlap)**2*local_norm2/(norm2**2)
            )
            grad_piece.backward()
        loss=1-fid
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        lf=float(loss.detach()); hist.append(lf)
        if lf<best[0]: best=(lf,{k:v.detach().clone() for k,v in model.state_dict().items()})
        save_training(model,opt,None,'anchor',best,hist,step+1)
        if step%args.print_every==0 or step==args.steps-1:
            print(f'anchor {step:5d} loss={lf:.4e} F={float(fid.detach()):.8f}')
    model.load_state_dict(best[1])
    contexts=model.m0.detach()[None,None].expand(args.train_protocols,args.t_steps,-1,-1).clone()
    return contexts,np.array(hist)

def project_context_neighborhood(contexts,center,radius):
    """Project each (..., C, D) context into ||M-center||_F <= radius."""
    delta=contexts-center
    distance=torch.linalg.vector_norm(delta,dim=(-2,-1),keepdim=True)
    scale=(radius/distance.clamp_min(torch.finfo(contexts.dtype).tiny)).clamp(max=1.0)
    return center+delta*scale


def fit_model(model,train_states,neighborhood=False):
    P=args.train_protocols; T=args.t_steps
    # Initialize a small smooth random walk in latent space around M0.
    ctx0=model.m0.detach().clone()
    increments=torch.randn(P,T-1,args.ctx_tokens,args.d_model,dtype=DTYPE)*0.01
    path=torch.cat([ctx0[None,None].expand(P,1,-1,-1), ctx0[None,None]+torch.cumsum(increments,dim=1)],dim=1)
    if neighborhood:
        path=project_context_neighborhood(path,ctx0,args.neighborhood_radius)
    contexts=nn.Parameter(path)
    opt=torch.optim.Adam(list(model.parameters())+[contexts],lr=args.lr)
    target=torch.tensor(train_states,dtype=CDTYPE)
    Q=P*T
    context_batch_size=args.context_batch_size or Q
    context_batch_size=min(context_batch_size,Q)
    target_flat=target.reshape(Q,DIM)
    sample_count=min(args.train_sample_count,DIM) if args.train_sample_count else DIM
    sample_scale=DIM/sample_count
    kind='neighborhood_walk' if neighborhood else 'trajectory'
    start_step,hist,best=restore_training(model,opt,contexts,kind)
    for step in range(start_step,args.steps):
        opt.zero_grad(set_to_none=True)
        if sample_count<DIM:
            sample_indices=np.random.choice(DIM,size=sample_count,replace=False)
            sample_index_tensor=torch.as_tensor(sample_indices,dtype=torch.long)
            bits=ALL_BITS_T[sample_index_tensor]
        else:
            sample_index_tensor=None
            bits=ALL_BITS_T
        fid_chunks=[]
        fit_loss_value=0.0
        for start in range(0,Q,context_batch_size):
            end=min(start+context_batch_size,Q)
            context_chunk=contexts.reshape(Q,args.ctx_tokens,args.d_model)[start:end]
            target_chunk=target_flat[start:end]
            if sample_index_tensor is not None:
                target_chunk=target_chunk[:,sample_index_tensor]
            psi=state_batch(model,context_chunk,bits=bits,normalize=(sample_index_tensor is None))
            ov=sample_scale*torch.sum(torch.conj(target_chunk)*psi,dim=-1)
            fids=torch.abs(ov)**2
            chunk_loss=torch.mean(1-fids)*((end-start)/Q)
            chunk_loss.backward()
            fit_loss_value+=float(chunk_loss.detach())
            fid_chunks.append(fids.detach())
        fids=torch.cat(fid_chunks)
        smooth=torch.mean((contexts[:,1:]-contexts[:,:-1])**2)
        l2=torch.mean(contexts**2)
        loss=args.smooth_weight*smooth+args.ctx_l2_weight*l2
        if neighborhood:
            local=torch.mean((contexts-ctx0)**2)
            loss=loss+args.ctx_local_weight*local
        lf=fit_loss_value+float(loss.detach()); hist.append(lf)
        # Keep the model and contexts that actually produced the measured loss.
        if lf<best[0]: best=(lf,{k:v.detach().clone() for k,v in model.state_dict().items()},contexts.detach().clone())
        loss.backward(); torch.nn.utils.clip_grad_norm_(list(model.parameters())+[contexts],1.0); opt.step()
        with torch.no_grad():
            if neighborhood:
                contexts.copy_(project_context_neighborhood(contexts,ctx0,args.neighborhood_radius))
            contexts[:,0].copy_(model.m0)
        save_training(model,opt,contexts,kind,best,hist,step+1)
        if step%args.print_every==0 or step==args.steps-1:
            label='neighborhood_walk' if neighborhood else 'fit'
            local_info=f' local={float(local.detach()):.3e}' if neighborhood else ''
            print(f'{label} {step:5d} loss={lf:.4e} meanF={float(fids.mean()):.6f} worstF={float(fids.min()):.6f} smooth={float(smooth):.3e}{local_info}')
    model.load_state_dict(best[1]); return best[2],np.array(hist)


def fit_neighborhood_walk(model,train_states):
    """Fit training targets using a local penalty and a bounded context path."""
    return fit_model(model,train_states,neighborhood=True)

# ----------------------------
# Exact SR/TDVP in context coordinates
# ----------------------------
def model_state(model,ctx):
    with torch.no_grad():
        return state_batch_full(model,ctx[None])[0].cpu().numpy()

def logpsi_jacobian(model,ctx,bits=None):
    # Returns logpsi and O for the supplied configurations (full basis by default).
    bits=ALL_BITS_T if bits is None else bits
    state_count=bits.shape[0]
    # jacrev enables differentiation of its context input itself. Keeping the
    # input or decoder weights grad-enabled retains unnecessary higher-order
    # graphs across the VJP chunks and can exhaust CPU virtual memory.
    x=ctx.detach().clone()
    def fun(flat):
        c=flat.reshape(args.ctx_tokens,args.d_model)
        lp=model.forward_logpsi(bits,c)
        return torch.cat([lp.real,lp.imag],dim=0)
    flat=x.reshape(-1)
    # Only context derivatives are needed; restore flags for callers that fit later.
    decoder_grad_parameters=[parameter for parameter in model.parameters() if parameter.requires_grad]
    for parameter in decoder_grad_parameters:
        parameter.requires_grad_(False)
    # Chunk the VJP batch for both sampled and full-basis SR updates. This
    # keeps peak allocator use bounded on CPU-only machines.
    if args.Ly >= 4 and args.d_model >= 24:
        jac_chunk_size=1
    elif args.d_model >= 40:
        jac_chunk_size=2
    else:
        jac_chunk_size=8
    try:
        with torch.no_grad():
            vals=fun(flat)
        J=torch.func.jacrev(fun,chunk_size=jac_chunk_size)(flat)
    finally:
        for parameter in decoder_grad_parameters:
            parameter.requires_grad_(True)
    lp=torch.complex(vals[:state_count],vals[state_count:])
    O=torch.complex(J[:state_count],J[state_count:])
    return lp.detach().cpu().numpy(),O.detach().cpu().numpy()


def rollout_cache_signature(model,contexts,training_times,fields,times):
    """Identify the exact decoder, learned paths, controls, time grid, and SR settings."""
    hasher=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        hasher.update(name.encode('utf-8'))
        array=value.detach().cpu().contiguous().numpy()
        hasher.update(str((array.shape,array.dtype)).encode('ascii'))
        hasher.update(array.tobytes())
    for value in (contexts,training_times,fields,times):
        if value is None:
            hasher.update(b'None')
            continue
        if isinstance(value,torch.Tensor): value=value.detach().cpu().numpy()
        array=np.asarray(value)
        hasher.update(str((array.shape,array.dtype)).encode('ascii'))
        hasher.update(array.tobytes())
    settings={key:getattr(args,key) for key in ('Lx','Ly','num_heads','num_layers','ctx_tokens',
              'd_model','dtype','hard_initial_anchor','sr_start_time','sr_reg','sr_rcond',
              'integrator','sr_sample_count')}
    if args.sr_optimizer_steps:
        settings.update(sr_optimizer_steps=args.sr_optimizer_steps,sr_optimizer_lr=args.sr_optimizer_lr)
    hasher.update(json.dumps(dict(schema=1,**settings),sort_keys=True).encode('ascii'))
    return hasher.hexdigest()


def optimize_sr_context(model,initial_context,target,fallback_context=None,resume=None,checkpoint=None):
    """Refine a finite SR proposal using only M and a fixed local Schrodinger target."""
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError('Freeze decoder weights before context-only SR optimization.')
    context=nn.Parameter(initial_context.detach().clone())
    optimizer=torch.optim.Adam([context],lr=args.sr_optimizer_lr)
    target=torch.as_tensor(target,dtype=torch.complex128).detach()
    target=target/torch.linalg.vector_norm(target)

    def objective(value):
        # Double-precision overlap/norm ratios avoid float32 fidelities above 1
        # influencing best-iterate selection; the decoder and M retain their dtype.
        psi=state_batch_full(model,value[None])[0].to(torch.complex128)
        overlap=torch.vdot(target,psi)
        return 1-torch.abs(overlap)**2/torch.real(torch.vdot(psi,psi))

    completed=0; elapsed=0.0
    with torch.no_grad():
        best_loss=float(objective(context)); best_context=context.detach().clone()
        initial_loss=best_loss
        if fallback_context is not None:
            fallback_loss=float(objective(fallback_context))
            if fallback_loss < best_loss:
                best_loss=fallback_loss; best_context=fallback_context.detach().clone()
    if resume is not None:
        completed=int(resume['completed'])
        if not 0 <= completed <= args.sr_optimizer_steps:
            raise ValueError('Invalid saved SR optimizer update count.')
        with torch.no_grad(): context.copy_(resume['context'])
        optimizer.load_state_dict(resume['optimizer'])
        best_context=resume['best_context'].detach().clone()
        best_loss=float(resume['best_loss']); initial_loss=float(resume['initial_loss'])
        elapsed=float(resume['elapsed_seconds'])
    started=time.perf_counter()
    for step in range(completed,args.sr_optimizer_steps):
        optimizer.zero_grad(set_to_none=True)
        loss=objective(context)
        value=float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError('Nonfinite context-only SR projection loss.')
        if value < best_loss:
            best_loss=value; best_context=context.detach().clone()
        loss.backward()
        if context.grad is None or not bool(torch.isfinite(context.grad).all()):
            raise FloatingPointError('Nonfinite context-only SR gradient.')
        optimizer.step()
        completed=step+1
        due=args.sr_optimizer_checkpoint_every and completed%args.sr_optimizer_checkpoint_every == 0
        if due or completed == args.sr_optimizer_steps:
            seconds=elapsed+time.perf_counter()-started
            if checkpoint is not None:
                checkpoint(dict(completed=completed,context=context.detach().clone(),
                                optimizer=optimizer.state_dict(),best_context=best_context,
                                best_loss=best_loss,initial_loss=initial_loss,elapsed_seconds=seconds))
            print(f'    SR context optimizer {completed}/{args.sr_optimizer_steps} '
                  f'best local F={1-best_loss:.12f} seconds={seconds:.2f}',flush=True)
    with torch.no_grad():
        value=float(objective(context))
    if not math.isfinite(value):
        raise FloatingPointError('Nonfinite final context-only SR projection loss.')
    if value < best_loss:
        best_loss=value; best_context=context.detach().clone()
    return best_context,dict(optimizer_updates=completed,projection_initial_fidelity=1-initial_loss,
                             projection_final_fidelity=1-best_loss,
                             optimizer_seconds=elapsed+time.perf_counter()-started)


def save_rollout_progress(path,payload,progress):
    temporary=path.with_suffix('.tmp')
    torch.save(payload,temporary)
    temporary.replace(path)
    temporary=path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(progress,indent=2),encoding='utf-8')
    temporary.replace(path.with_suffix('.json'))

def sr_mdot(model,ctx,hx,hz,reg=None):
    sample_count=min(args.sr_sample_count,DIM) if args.sr_sample_count else DIM
    sampled=sample_count<DIM
    if sampled:
        sample_indices=np.random.choice(DIM,size=sample_count,replace=False)
        sample_tensor=torch.as_tensor(sample_indices,dtype=torch.long)
        sample_bits=ALL_BITS_T[sample_tensor]
        lp,O=logpsi_jacobian(model,ctx,sample_bits)
        psi=np.exp(lp)
        diagonal=-JZZ*ZZ[sample_indices]-hz*ZSUM[sample_indices]
        neighbor_indices=sample_indices[:,None]^(1<<np.arange(N,dtype=np.int64)[None,:])
        neighbor_bits=ALL_BITS_T[torch.as_tensor(neighbor_indices.reshape(-1),dtype=torch.long)]
        with torch.no_grad():
            neighbor_lp=model.forward_logpsi(neighbor_bits,ctx).reshape(sample_count,N)
        ratios=np.exp(neighbor_lp.cpu().numpy()-lp[:,None])
        El=diagonal-hx*ratios.sum(axis=1)
    else:
        lp,O=logpsi_jacobian(model,ctx)
        psi=np.exp(lp); psi=psi/np.linalg.norm(psi)
        H=H_sparse(hx,hz); Hpsi=H@psi
        denom=np.where(np.abs(psi)>1e-300,psi,1e-300+0j)
        El=Hpsi/denom
    w=np.abs(psi)**2; w=w/w.sum()
    Om=(w[:,None]*O).sum(axis=0); Em=(w*El).sum()
    Ot=O-Om; Et=El-Em
    S=np.real(Ot.conj().T@(w[:,None]*Ot))
    F=np.imag(Ot.conj().T@(w*Et))
    scale=np.trace(S)/max(S.shape[0],1); lam=(args.sr_reg if reg is None else reg)*max(scale,1e-14)
    # SVD-based stable solve: preserve diagnostics and suppress numerical null modes.
    ev,U=np.linalg.eigh((S+S.T)/2)
    cutoff=args.sr_rcond*max(ev.max(),1e-30)
    inv=np.where(ev>cutoff,1/(ev+lam),0.0)
    v=U@(inv*(U.T@F))
    # tangent residual with unregularized S
    varH=float(np.real((w*np.abs(Et)**2).sum()))
    res=max(varH-2*float(F@v)+float(v@S@v),0.0)
    coverage=1-res/max(varH,1e-30)
    rank=int(np.sum(ev>cutoff))
    # unregularized optimal coverage using pseudoinverse, useful as expressivity metric independent of lambda
    pinv=np.where(ev>cutoff,1/ev,0.0)
    vp=U@(pinv*(U.T@F))
    res_opt=max(varH-2*float(F@vp)+float(vp@S@vp),0.0)
    cov_opt=1-res_opt/max(varH,1e-30)
    return torch.tensor(v.reshape(args.ctx_tokens,args.d_model),dtype=DTYPE),dict(
        coverage=coverage,coverage_opt=cov_opt,rank=rank,varH=varH,lam=lam,
        cond=float(ev.max()/max(ev[ev>cutoff].min(),1e-30)) if rank else np.inf,
        mdot_rms=float(np.sqrt(np.mean(v*v))),energy=float(np.real(Em)))

def site_probabilities(psi):
    """Return marginal probabilities P(up), P(down) at each site."""
    psi=np.asarray(psi,dtype=np.complex128)
    psi=psi/np.linalg.norm(psi)
    probs=np.abs(psi)**2
    out=np.zeros((N,2),dtype=float)
    for i in range(N):
        bits=(idx_np>>i)&1
        out[i,0]=float(probs[bits==0].sum())
        out[i,1]=float(probs[bits==1].sum())
    return out

def save_probability_plots(result, exact_states, q):
    """Save 2D heatmaps and 3D surfaces of site probabilities."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels=[r'$P_i(\uparrow)$',r'$P_i(\downarrow)$']
    var=result['site_probs']
    exact=np.stack([site_probabilities(psi) for psi in exact_states])
    times=result['times']
    sites=np.arange(N)
    site_labels=[f'({i % args.Lx},{i // args.Lx})' for i in sites]
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
    for k,label in enumerate(labels):
        for col,(data,title) in enumerate(((var,'Variational'),(exact,'Exact'))):
            im=axes[k,col].imshow(data[:,:,k].T,aspect='auto',origin='lower',
                                  extent=[times[0],times[-1],0,N-1],cmap='viridis',vmin=0,vmax=1)
            axes[k,col].set_title(f'{title} {label}')
            axes[k,col].set_xlabel('Time $t$'); axes[k,col].set_ylabel('Site $(x,y)$')
            axes[k,col].set_xticks(times); axes[k,col].set_yticks(sites)
            axes[k,col].set_yticklabels(site_labels)
            fig.colorbar(im,ax=axes[k,col],shrink=.85)
    fig.suptitle(f'Site probabilities, test protocol {q}',y=.995)
    fig.tight_layout()
    path2d=PLOT_DIR/f'site_probabilities_test_{q}.png'
    fig.savefig(path2d,dpi=180); plt.close(fig)

    time_grid,site_grid=np.meshgrid(times,sites,indexing='ij')
    fig=plt.figure(figsize=(14,8))
    for k,label in enumerate(labels):
        ax=fig.add_subplot(2,2,k+1,projection='3d')
        ax.plot_surface(time_grid,site_grid,var[:,:,k],cmap='viridis',vmin=0,vmax=1,linewidth=0)
        ax.set_title(f'Variational {label}'); ax.set_xlabel('Time $t$'); ax.set_ylabel('Site $i$'); ax.set_zlabel('Probability'); ax.set_zlim(0,1)
        ax=fig.add_subplot(2,2,k+3,projection='3d')
        ax.plot_surface(time_grid,site_grid,exact[:,:,k],cmap='viridis',vmin=0,vmax=1,linewidth=0)
        ax.set_title(f'Exact {label}'); ax.set_xlabel('Time $t$'); ax.set_ylabel('Site $i$'); ax.set_zlabel('Probability'); ax.set_zlim(0,1)
    fig.suptitle(f'3D site probabilities, test protocol {q}'); fig.tight_layout()
    path3d=PLOT_DIR/f'site_probabilities_3d_test_{q}.png'
    fig.savefig(path3d,dpi=180); plt.close(fig)
    print(f'Saved 2D plot: {path2d.resolve()}')
    print(f'Saved 3D plot: {path3d.resolve()}')

def learned_context_at_time(path,times,time):
    """Interpolate physical training times without extrapolating the learned path."""
    times=np.asarray(times,dtype=float)
    if path.ndim != 3 or len(times) != len(path) or len(times) == 0:
        raise ValueError('A learned warmup requires a context path and its matching training times.')
    if not np.isfinite(times).all() or not bool(torch.isfinite(path).all()):
        raise ValueError('Learned context paths and training times must be finite.')
    # Anchor fitting records all targets at t=0 and returns a constant M0 path.
    if np.all(times == times[0]):
        if not torch.allclose(path,path[0].expand_as(path)):
            raise ValueError('Repeated training times require a constant anchor context path.')
        return path[0].detach().clone()
    if np.any(np.diff(times) <= 0):
        raise ValueError('Training times must increase strictly for context interpolation.')
    if time < times[0]-1e-12 or time > times[-1]+1e-12:
        raise ValueError(f'Learned path covers [{times[0]:.6g}, {times[-1]:.6g}], '
                         f'but warmup requests t={time:.6g}; extend --fit-t-max and retrain.')
    right=int(np.searchsorted(times,time,side='right'))
    if right == 0: return path[0].detach().clone()
    if right >= len(times): return path[-1].detach().clone()
    left=right-1; fraction=(time-times[left])/(times[right]-times[left])
    return ((1-fraction)*path[left]+fraction*path[right]).detach().clone()


def rollout_time_grid():
    times=np.linspace(0,args.t_max,args.t_steps)
    if args.sr_start_time > 0:
        close=np.flatnonzero(np.isclose(times,args.sr_start_time,rtol=0,atol=1e-12))
        if close.size:
            times[close[0]]=args.sr_start_time
        else:
            times=np.sort(np.append(times,args.sr_start_time))
    return times


def rollout(model,fields,exact_states,times=None,warmup_path=None,warmup_times=None,
            checkpoint_path=None,checkpoint_signature=None,test_index=0):
    times=np.linspace(0,args.t_max,len(fields)) if times is None else np.asarray(times)
    if args.sr_start_time > 0:
        if warmup_path is None:
            raise ValueError('Delayed SR requires a learned context path.')
        # Validate the endpoint before beginning any rollout work.
        learned_context_at_time(warmup_path,warmup_times,args.sr_start_time)
    ctx=model.m0.detach().clone(); Ms=[ctx.cpu().numpy()]; mdots=[]; diags=[]; gf=[]; localF=[]
    sr_active=[]
    if args.sr_start_time > 0:
        ctx=learned_context_at_time(warmup_path,warmup_times,times[0]); Ms=[ctx.cpu().numpy()]
    psi=model_state(model,ctx); gf.append(abs(np.vdot(exact_states[0],psi))**2)
    site_probs=[site_probabilities(psi)]
    start_interval=0; resumed_inner=None
    if checkpoint_path is not None and checkpoint_path.exists():
        saved=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        if saved.get('signature') != checkpoint_signature or saved.get('test') != test_index:
            raise ValueError('Saved partial SR rollout belongs to different inputs or settings.')
        start_interval=int(saved['next_interval']); resumed_inner=saved['inner']
        history=saved['history']
        Ms,mdots,diags,gf,localF,sr_active,site_probs=[history[key] for key in
            ('Ms','mdots','diags','gf','localF','sr_active','site_probs')]
        if len(Ms) != start_interval+1 or len(diags) != start_interval:
            raise ValueError('Invalid partial SR rollout history.')
        ctx=saved['context'].detach().clone(); psi=saved['psi']
        np.random.set_state(saved['numpy_rng']); torch.set_rng_state(saved['torch_rng'])
        print(f'Resumed partial SR test {test_index} at interval {start_interval}; '
              f'inner updates={resumed_inner["completed"] if resumed_inner else 0}',flush=True)

    def checkpoint(next_interval,inner=None):
        if checkpoint_path is None:
            return
        completed_sr=int(sum(sr_active))
        completed_updates=sum(item.get('optimizer_updates',0) for item in diags)
        inner_completed=int(inner['completed']) if inner else 0
        payload=dict(signature=checkpoint_signature,test=test_index,next_interval=next_interval,
                     inner=inner,context=ctx.detach().clone(),psi=psi,
                     history=dict(Ms=Ms,mdots=mdots,diags=diags,gf=gf,localF=localF,
                                  sr_active=sr_active,site_probs=site_probs),
                     numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state())
        progress=dict(state='optimizing_context' if inner else 'interval_complete',test=test_index,
                      completed_sr_intervals=completed_sr,total_sr_intervals=int(np.sum(times[:-1]>=args.sr_start_time)),
                      interval_index=next_interval,physical_time=float(times[next_interval]),
                      optimizer_updates_in_interval=inner_completed,
                      optimizer_updates_per_interval=args.sr_optimizer_steps,
                      completed_optimizer_updates=completed_updates+inner_completed,
                      latest_global_fidelity=float(gf[-1]),
                      best_local_fidelity=1-inner['best_loss'] if inner else (float(localF[-1]) if localF else None),
                      updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        save_rollout_progress(checkpoint_path,payload,progress)

    for t in range(start_interval,len(times)-1):
        dt=times[t+1]-times[t]
        hx=.5*(fields[t,0]+fields[t+1,0]); hz=.5*(fields[t,1]+fields[t+1,1])
        active=bool(times[t] >= args.sr_start_time)
        if not active:
            if times[t+1] > args.sr_start_time+1e-12:
                raise ValueError('Rollout time grid must include the exact SR start time.')
            nextctx=learned_context_at_time(warmup_path,warmup_times,times[t+1])
            v=(nextctx-ctx)/dt
            d=dict(coverage=np.nan,coverage_opt=np.nan,rank=np.nan,cond=np.nan,mdot_rms=np.nan)
        elif args.integrator=='euler':
            v,d=sr_mdot(model,ctx,hx,hz); nextctx=ctx+dt*v
        else:
            v1,d=sr_mdot(model,ctx,hx,hz)
            pred=ctx+dt*v1
            # Hamiltonian at same midpoint; this is explicit Heun for autonomous-in-step tangent field.
            v2,d2=sr_mdot(model,pred,hx,hz)
            nextctx=ctx+.5*dt*(v1+v2)
            # average geometric diagnostics at endpoints
            for k in ['coverage','coverage_opt','mdot_rms']:
                d[k]=.5*(d[k]+d2[k])
            d['rank']=min(d['rank'],d2['rank']); d['cond']=max(d['cond'],d2['cond'])
            v=.5*(v1+v2)
        # Reuse the previous step's variational state instead of evaluating it
        # again; psi is exactly the model state for the current context.
        psi_t=psi; target=evolve_step(psi_t,hx,hz,dt=dt)
        if active and args.sr_optimizer_steps:
            print(f'  context refinement interval={t} t={times[t]:.9g}->{times[t+1]:.9g} '
                  f'updates={args.sr_optimizer_steps}',flush=True)
            nextctx,projection=optimize_sr_context(model,nextctx,target,fallback_context=ctx,
                resume=resumed_inner,checkpoint=lambda inner:checkpoint(t,inner))
            resumed_inner=None
            v=(nextctx-ctx)/dt
            d.update(projection,mdot_rms=float(torch.sqrt(torch.mean(v*v))))
        psi_next=model_state(model,nextctx); localF.append(abs(np.vdot(target,psi_next))**2)
        ctx=nextctx.detach(); Ms.append(ctx.cpu().numpy()); mdots.append(v.detach().cpu().numpy()); diags.append(d)
        psi=psi_next; gf.append(abs(np.vdot(exact_states[t+1],psi))**2)
        site_probs.append(site_probabilities(psi))
        sr_active.append(active)
        if active and args.sr_optimizer_steps:
            checkpoint(t+1)
        if (t+1)%args.print_every == 0 or t == len(times)-2:
            print(f'  rollout t={times[t+1]:.6g} SR={active} F={gf[-1]:.8f}',flush=True)
    return dict(M=np.array(Ms),Mdot=np.array(mdots),global_fid=np.array(gf),local_fid=np.array(localF),
                site_probs=np.stack(site_probs),diags=diags,times=times,sr_active=np.array(sr_active),
                optimizer_updates=np.array([d.get('optimizer_updates',0) for d in diags]),
                projection_initial_fidelity=np.array([d.get('projection_initial_fidelity',np.nan) for d in diags]),
                projection_final_fidelity=np.array([d.get('projection_final_fidelity',np.nan) for d in diags]))

# ----------------------------
# Main
# ----------------------------
print(f'N={N}, DIM={DIM}, context P={args.ctx_tokens*args.d_model}, dtype={args.dtype}')
train_fields=gen_fields(args.field_seed,args.train_protocols)
train_times=np.linspace(0.0,min(args.fit_t_max,args.t_max),args.t_steps)
training_target_method=args.training_target_method
test_fields=(gen_fields(args.test_field_seed,args.test_protocols) if args.test_family=='random' else (gen_ood_fields(args.test_protocols) if args.test_family=='ood' else gen_stress_fields(args.test_protocols)))
rollout_times=rollout_time_grid()
field_times=np.linspace(0,args.t_max,args.t_steps)
test_fields=np.stack([np.column_stack([np.interp(rollout_times,field_times,f[:,k]) for k in range(2)]) for f in test_fields])
test_states=trajectories(test_fields,rollout_times) if not args.skip_rollout else np.empty((0,))
model=ContextNQS()
training_config=vars(args).copy()
training_source=None
training_checkpoint_sha256=None
if args.load_model:
    ck=torch.load(args.load_model,map_location='cpu',weights_only=False)
    training_config=ck.get('training_config',ck.get('args',{}))
    for key in ('Lx','Ly','d_model','num_heads','num_layers','ctx_tokens','dtype','hard_initial_anchor','fit_mode','train_protocols'):
        if key in training_config and training_config[key] != getattr(args,key):
            raise ValueError(f'Loaded checkpoint configuration differs for {key}.')
    model.load_state_dict(ck['model']); contexts=ck.get('contexts')
    training_source=ck.get('training_source')
    training_checkpoint_sha256=ck.get('training_checkpoint_sha256')
    source_path=Path(args.load_model).resolve()
    if training_source is None and source_path != OUT/'model.pt':
        training_source=str(source_path)
        training_checkpoint_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest()
    hist=np.asarray(ck.get('fit_hist',[]))
    # Retain a checkpoint's training provenance; never relabel an older exact-trained model.
    training_target_method=ck.get('training_target_method','legacy_unspecified')
    train_fields=np.asarray(ck.get('train_fields',train_fields))
    train_times=np.asarray(ck.get('train_times',[]),dtype=np.float64)
    train_fid=np.asarray(ck.get('train_fid',[]))
    print(f'Reusing frozen checkpoint trained on {len(train_times)} time points; '
          f'rollout grid requests {args.t_steps} points.',flush=True)
else:
    st=time.time();
    if args.fit_mode in ('trajectory','neighborhood_walk'):
        if args.training_target_method == 'exact_trajectory':
            train_states=trajectories(train_fields)
            print(f'Pretraining targets: exact time-dependent trajectories, 0 <= t <= {args.t_max:.6g}')
        else:
            train_states=first_order_training_states(train_fields,train_times)
            print(f'Pretraining targets: normalized first-order expansion, 0 <= t <= {train_times[-1]:.6g}')
        if args.fit_mode=='neighborhood_walk':
            print(f'Context neighborhood: radius={args.neighborhood_radius:.6g}, local weight={args.ctx_local_weight:.6g}')
            contexts,hist=fit_neighborhood_walk(model,train_states)
        else:
            contexts,hist=fit_model(model,train_states)
    else:
        training_target_method='anchor'
        train_times=np.zeros(args.t_steps)
        train_states=np.broadcast_to(initial_state(),(args.train_protocols,args.t_steps,DIM))
        contexts,hist=fit_anchor_only(model)
    print('fit seconds',time.time()-st)
    with torch.no_grad():
        contexts_flat=contexts.reshape(args.train_protocols*args.t_steps,args.ctx_tokens,args.d_model)
        eval_batch_size=args.context_batch_size or contexts_flat.shape[0]
        psi_parts=[
            state_batch_full(model,contexts_flat[start:start+eval_batch_size])
            for start in range(0,contexts_flat.shape[0],eval_batch_size)
        ]
        psi=torch.cat(psi_parts,dim=0).reshape(args.train_protocols,args.t_steps,DIM)
        tar=torch.tensor(train_states,dtype=CDTYPE); train_fid=(torch.abs(torch.sum(torch.conj(tar)*psi,dim=-1))**2).cpu().numpy()

# Cached training diagnostics also allow checkpoint-only rollouts on a different time grid.
oracle_mean=float(train_fid.mean()) if train_fid.size else None
oracle_worst=float(train_fid.min()) if train_fid.size else None
print('training target method',training_target_method)
print('training target fidelity mean/worst',oracle_mean,oracle_worst)
if args.save_model:
    torch.save({'model':model.state_dict(),'contexts':contexts,'args':vars(args),
                'training_target_method':training_target_method,'train_times':train_times,
                'train_fields':train_fields,'train_fid':train_fid,'fit_hist':hist,
                'training_config':training_config,'training_source':training_source,
                'training_checkpoint_sha256':training_checkpoint_sha256},OUT/'model.tmp')
    (OUT/'model.tmp').replace(OUT/'model.pt')

if args.skip_rollout:
    summary=dict(config=vars(args),training_target_method=training_target_method,
                 training_config=training_config,training_source=training_source,
                 training_checkpoint_sha256=training_checkpoint_sha256,
                 training_times=train_times.tolist(),oracle_mean=oracle_mean,
                 oracle_worst=oracle_worst,tests=[],avg_test_mean_global=None,
                 avg_test_final_global=None,avg_coverage_opt=None)
    with open(OUT/'summary.json','w') as f: json.dump(summary,f,indent=2)
    np.savez_compressed(
        OUT/'results.npz',
        train_fields=train_fields,
        train_times=train_times,
        training_target_method=np.asarray(training_target_method),
        train_fid=train_fid,
        fit_hist=hist,
    )
    print('Rollouts skipped; training-fit outputs saved.')
    raise SystemExit(0)

# Test SR rollouts.
model.requires_grad_(False)
if args.sr_start_time > 0:
    if contexts is None or contexts.ndim != 4 or len(contexts) == 0:
        raise ValueError('Delayed SR requires saved training-context paths.')
    for path in contexts:
        learned_context_at_time(path,train_times,args.sr_start_time)
    print(f'Learned-path warmup through t={args.sr_start_time:.6g}; '
          'test q replays training path q modulo the number of training protocols.')
cache_signature=rollout_cache_signature(model,contexts,train_times,test_fields,rollout_times) if args.resume_rollouts else None
rolls=[]
for q in range(args.test_protocols):
    print('rollout test',q)
    warmup_protocol=q%len(contexts) if args.sr_start_time > 0 else None
    path=contexts[warmup_protocol] if warmup_protocol is not None else None
    cache_path=OUT/f'rollout_test_{q}.pt'
    cached=None
    if args.resume_rollouts and cache_path.exists():
        candidate=torch.load(cache_path,map_location='cpu',weights_only=False)
        if candidate.get('signature') == cache_signature and candidate.get('test') == q:
            cached=candidate
    if cached is not None:
        r=cached['result']
        np.random.set_state(cached['numpy_rng'])
        torch.set_rng_state(cached['torch_rng'])
        print(f'Reused saved rollout test {q}',flush=True)
    else:
        r=rollout(model,test_fields[q],test_states[q],times=rollout_times,warmup_path=path,warmup_times=train_times,
                  checkpoint_path=OUT/f'rollout_progress_test_{q}.pt' if args.resume_rollouts and args.sr_optimizer_steps else None,
                  checkpoint_signature=cache_signature,test_index=q)
        r['warmup_protocol']=warmup_protocol
        if args.resume_rollouts:
            temporary=cache_path.with_suffix('.tmp')
            torch.save(dict(signature=cache_signature,test=q,result=r,numpy_rng=np.random.get_state(),
                            torch_rng=torch.get_rng_state()),temporary)
            temporary.replace(cache_path)
    rolls.append(r)
    save_probability_plots(r,test_states[q],q)
    cov=np.array([d['coverage_opt'] for d in r['diags']])[r['sr_active']]; rk=np.array([d['rank'] for d in r['diags']])[r['sr_active']]
    print('  mean/final global F',r['global_fid'].mean(),r['global_fid'][-1],'mean SR local F',r['local_fid'][r['sr_active']].mean(),'cov opt',cov.mean(),cov.min(),'rank med',np.median(rk))

summ=[]
for q,r in enumerate(rolls):
    active=r['sr_active']
    cov=np.array([d['coverage'] for d in r['diags']])[active]; covo=np.array([d['coverage_opt'] for d in r['diags']])[active]; rk=np.array([d['rank'] for d in r['diags']])[active]
    sr_local=r['local_fid'][active]
    switch_index=int(np.searchsorted(r['times'],args.sr_start_time))
    summ.append(dict(test=q,mean_global_fid=float(r['global_fid'].mean()),final_global_fid=float(r['global_fid'][-1]),
                     warmup_training_protocol=r['warmup_protocol'],sr_start_fid=float(r['global_fid'][switch_index]),
                     mean_sr_global_fid=float(r['global_fid'][switch_index:].mean()),
                     mean_local_fid=float(sr_local.mean()),worst_local_fid=float(sr_local.min()),
                     mean_coverage=float(cov.mean()),mean_coverage_opt=float(covo.mean()),worst_coverage_opt=float(covo.min()),
                     median_rank=float(np.median(rk)),max_rank=int(rk.max()),
                     sr_optimizer_updates=int(r.get('optimizer_updates',np.zeros_like(active)).sum())))
summary=dict(config=vars(args),training_target_method=training_target_method,
             training_config=training_config,training_source=training_source,
             training_checkpoint_sha256=training_checkpoint_sha256,
             training_times=train_times.tolist(),oracle_mean=oracle_mean,oracle_worst=oracle_worst,tests=summ,
             avg_test_mean_global=float(np.mean([s['mean_global_fid'] for s in summ])),avg_test_final_global=float(np.mean([s['final_global_fid'] for s in summ])),
             avg_coverage_opt=float(np.mean([s['mean_coverage_opt'] for s in summ])))
print(json.dumps(summary,indent=2))
with open(OUT/'summary.json','w') as f: json.dump(summary,f,indent=2)
save_data = {
    "train_fields": train_fields,
    "train_times": train_times,
    "training_target_method": np.asarray(training_target_method),
    "test_fields": test_fields,
    "times": rollout_times,
    "sr_start_time": np.asarray(args.sr_start_time),
    "train_fid": train_fid,
    "fit_hist": hist,
}

for i, r in enumerate(rolls):
    save_data[f"gfid_{i}"] = r["global_fid"]
    save_data[f"lfid_{i}"] = r["local_fid"]
    save_data[f"M_{i}"] = r["M"]
    save_data[f"Mdot_{i}"] = r["Mdot"]
    save_data[f"sr_active_{i}"] = r["sr_active"]
    save_data[f"site_probs_{i}"] = r["site_probs"]
    save_data[f"coverage_{i}"] = np.array(
        [d["coverage_opt"] for d in r["diags"]]
    )
    save_data[f"rank_{i}"] = np.array(
        [d["rank"] for d in r["diags"]]
    )
    if 'optimizer_updates' in r:
        save_data[f'optimizer_updates_{i}']=r['optimizer_updates']
        save_data[f'projection_initial_fidelity_{i}']=r['projection_initial_fidelity']
        save_data[f'projection_final_fidelity_{i}']=r['projection_final_fidelity']

np.savez_compressed(OUT / "results.npz", **save_data)
