import json
import os
import sys
import time

import torch
import torch.distributed as dist
import torchvision
from torchvision import transforms

root, ledger, cell = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
EPOCHS = int(os.environ.get("WAIT_IMG_EPOCHS", "5"))
MODEL = os.environ.get("WAIT_IMG_MODEL", "mobilenet")
WORKERS, THREADS, BATCH, EVAL_BATCH = int(os.environ.get("WAIT_IMG_WORKERS", "4")), 4, 32, 64
PREFETCH = int(os.environ.get("WAIT_IMG_PREFETCH", "4"))
SIZE = {"mobilenet": 128, "tiny": 64}[MODEL]
EVAL_SIZE = int(os.environ.get("WAIT_IMG_EVAL_SIZE")
                or round(SIZE * float(os.environ.get("WAIT_IMG_EVAL_SCALE") or 1)))
rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["WAIT_SCALE"])
os.environ.setdefault("MASTER_ADDR", os.environ["WAIT_COORDINATOR"])
os.environ.setdefault("MASTER_PORT", "47812")
dist.init_process_group("gloo", rank=rank, world_size=world)
torch.set_num_threads(THREADS)
torch.manual_seed(0)


def tiny():
    layers, c = [], 3
    for n in (16, 32, 64):
        layers += [torch.nn.Conv2d(c, n, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2)]
        c = n
    return torch.nn.Sequential(*layers, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                               torch.nn.Linear(64, 10))


net = torchvision.models.mobilenet_v3_small(num_classes=10) if MODEL == "mobilenet" else tiny()
tf = transforms.Compose([transforms.Resize(SIZE), transforms.CenterCrop(SIZE),
                         transforms.ToTensor()])
vtf = transforms.Compose([transforms.Resize(EVAL_SIZE), transforms.CenterCrop(EVAL_SIZE),
                          transforms.ToTensor()])


def worker_init(_):
    if os.environ.get("WAIT_DARSHAN_WORKER_EXIT"):
        import ctypes
        libc = ctypes.CDLL(None)
        os._exit = lambda code: libc.exit(code)
model = torch.nn.parallel.DistributedDataParallel(net)
opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
lossf = torch.nn.CrossEntropyLoss()

dist.barrier()
t0 = time.monotonic()
train = torchvision.datasets.ImageFolder(os.path.join(root, "train"), tf)
val = torchvision.datasets.ImageFolder(os.path.join(root, "val"), vtf)
t_scan = time.monotonic()
sampler = torch.utils.data.distributed.DistributedSampler(train, shuffle=True, seed=0)
loader = torch.utils.data.DataLoader(train, batch_size=BATCH, sampler=sampler,
                                     num_workers=WORKERS, prefetch_factor=PREFETCH,
                                     worker_init_fn=worker_init)
vs = torch.utils.data.distributed.DistributedSampler(val, shuffle=False)
vloader = torch.utils.data.DataLoader(val, batch_size=EVAL_BATCH, sampler=vs, num_workers=0)

mine = {k: [] for k in ("train_s", "train_wait_s", "eval_own_s", "eval_load_s")}
rel = {"train_release_s": [], "eval_release_s": [], "accuracy": []}
t_prev = t_scan
for epoch in range(EPOCHS):
    sampler.set_epoch(epoch)
    model.train()
    wait_s = 0.0
    it = iter(loader)
    while True:
        a = time.monotonic()
        try:
            x, y = next(it)
        except StopIteration:
            break
        wait_s += time.monotonic() - a
        opt.zero_grad()
        lossf(model(x), y).backward()
        opt.step()
    t_train = time.monotonic()
    model.eval()
    load_s, correct, seen = 0.0, 0, 0
    with torch.no_grad():
        vit = iter(vloader)
        while True:
            a = time.monotonic()
            try:
                x, y = next(vit)
            except StopIteration:
                break
            load_s += time.monotonic() - a
            correct += int((model(x).argmax(1) == y).sum())
            seen += len(y)
    t_evalown = time.monotonic()
    acc = torch.tensor([correct, seen], dtype=torch.float64)
    dist.all_reduce(acc)
    t_end = time.monotonic()
    mine["train_s"].append(t_train - t_prev)
    mine["train_wait_s"].append(wait_s)
    mine["eval_own_s"].append(t_evalown - t_train)
    mine["eval_load_s"].append(load_s)
    # Training ends per rank. The evaluation phase runs from there to the all_reduce release.
    rel["train_release_s"].append(t_train - t_prev)
    rel["eval_release_s"].append(t_end - t_train)
    rel["accuracy"].append(float(acc[0] / acc[1]))
    t_prev = t_end

mine["host"] = os.uname()[1]
got = [None] * world
dist.all_gather_object(got, mine)
if rank == 0:
    row = dict(cell)
    row.update({"ranks": world, "epochs": EPOCHS, "model": MODEL, "image_size": SIZE,
                "total_s": t_prev - t0, "scan_s": t_scan - t0,
                "train_images": len(train), "val_images": len(val), "workers": WORKERS, "prefetch_factor": PREFETCH,
                "eval_image_size": EVAL_SIZE,
                "threads": THREADS, "batch": BATCH, "eval_batch": EVAL_BATCH,
                "hosts": sorted({g["host"] for g in got}),
                "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    # Rank 0's phases, then the per-epoch max over ranks of each stage.
    row["rank0_train_s"] = rel["train_release_s"]
    row["rank0_eval_release_s"] = rel["eval_release_s"]
    row["accuracy"] = rel["accuracy"]
    for k in ("train_s", "train_wait_s", "eval_own_s", "eval_load_s"):
        row[k + "_max"] = [max(g[k][e] for g in got) for e in range(EPOCHS)]
    with open(ledger, "a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
dist.destroy_process_group()
