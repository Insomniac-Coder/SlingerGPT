"""SlingerGPT nano: the rented 8x B200 server and its data disk on Nebius (copy of the 492M script, 2 Dec; research/nano/CLOUD_TEST.md).

    python research/nano/nebius_ctl.py check                      sign-in, GPU quotas, B200 platform and presets (free)
    python research/nano/nebius_ctl.py prices                     today's spot price per GPU-hour, by platform (free)
    python research/nano/nebius_ctl.py availability               whether 8-GPU servers can start now, spot and regular (free)
    python research/nano/nebius_ctl.py status                     what exists now, and its state (free)
    python research/nano/nebius_ctl.py price --max 3.000 --yes    the most to pay per GPU-hour for spot (a pricing policy)
    (price and create-server take --gpu b200 (default) or --gpu h200)
    python research/nano/nebius_ctl.py create-disk --yes          the 1 TB data disk (network SSD; owner, 18 November)
    python research/nano/nebius_ctl.py create-server --yes        8x B200 (or --gpu h200) spot server, data disk at /data
    python research/nano/nebius_ctl.py stop --yes | start --yes | delete-server --yes | delete-disk --yes
    python research/nano/nebius_ctl.py ssh                        the command to log in
    python research/nano/nebius_ctl.py cost [--limit 40 --watch 5]   spending so far (estimate); at the limit: save,
                                                                download the logs and last checkpoint, stop the server
    python research/nano/nebius_ctl.py save [--run nano_test]     save and download without stopping
    (every command takes --region us-north1 etc. to work in that region's default project, e.g. B300 spot)
    python research/nano/nebius_ctl.py create-bucket --yes        Nebius storage for copies of the model, and its access key
    python research/nano/nebius_ctl.py send-keys                  the storage key to the server (for the trainer's --bucket)
    python research/nano/nebius_ctl.py bucket                     what is in the storage (free)
    python research/nano/nebius_ctl.py download [--file 50B.pt]   the newest model from the storage: no server needed

Everything that costs money needs --yes, and the session asks the owner first (TRAINING_PLAN.md section 1).
The server is disposable; the data disk holds everything that matters. If this sandbox loses its SSH key, run
create-server again: a new key is made and the new server gets the same data disk.

Credentials come from the environment (the cloud session's settings): NEBIUS_PRIVATE_KEY_B64 (the private key, as
one base64 line or as the PEM text itself), NEBIUS_KEY_ID, NEBIUS_SERVICE_ACCOUNT_ID, NEBIUS_PROJECT_ID, NEBIUS_REGION.
The key is written to a file only this user can read and is never printed.
"""
import argparse, asyncio, base64, json, os, subprocess, sys
from pathlib import Path

NAME = "slingergpt-nano"
DISK = "slingergpt-nano-data"
BOOT = "slingergpt-nano-boot"
POLICY = "slingergpt-nano-spot"
GPUS = {   # --gpu: the platform and its 8-GPU preset (checked against the platform's presets by `check`)
    "b200": ("gpu-b200-sxm", "8gpu-160vcpu-1792gb"),
    "b200a": ("gpu-b200-sxm-a", "8gpu-160vcpu-1792gb"),   # me-west1's B200 (2 Dec: spot "medium" there, "low" in us-central1)
    "rtx6000a": ("gpu-rtx6000-a", "8gpu-192vcpu-1744gb"),   # RTX PRO 6000 Blackwell (sm_120, as the laptop), uk-south2 / eu-south1
    "rtx6000": ("gpu-rtx6000", "8gpu-192vcpu-1744gb"),      # the same in us-central1
    "h200": ("gpu-h200-sxm", "8gpu-128vcpu-1600gb"),   # the owner already has 8 of these in us-central1 (18 November)
    "b300": ("gpu-b300-sxm", "8gpu-192vcpu-2768gb"),   # spot in us-north1 and eu-west2 (not us-central1)
}
PLATFORM, PRESET = GPUS["b200"]
IMAGE_FAMILIES = ["ubuntu24.04-cuda13-latest", "ubuntu24.04-cuda13.0", "ubuntu24.04-cuda12"]   # first one the region has
SSH_KEY = Path.home() / ".ssh" / "slingergpt_nano"
STORAGE_KEY = Path.home() / ".nebius" / "slingergpt_storage_key.json"   # the bucket's access key; never printed
KEY_FILE = Path.home() / ".nebius" / "slingergpt_sa_key.pem"


def credentials():
    need = ["NEBIUS_PRIVATE_KEY_B64", "NEBIUS_KEY_ID", "NEBIUS_SERVICE_ACCOUNT_ID", "NEBIUS_PROJECT_ID"]
    missing = [n for n in need if not os.environ.get(n)]
    if missing:
        sys.exit(f"missing in the environment settings: {', '.join(missing)}")
    raw = os.environ["NEBIUS_PRIVATE_KEY_B64"].strip()
    pem = raw if raw.startswith("-----BEGIN") else base64.b64decode(raw).decode()
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(pem if pem.endswith("\n") else pem + "\n")
    os.chmod(KEY_FILE, 0o600)
    return os.environ["NEBIUS_PROJECT_ID"]


def sdk():
    from nebius.sdk import SDK
    extra = {}
    if sys.platform == "win32":   # on Windows the SDK asks for certifi-win32; certifi's own bundle does the job
        import certifi, grpc
        extra["tls_credentials"] = grpc.ssl_channel_credentials(Path(certifi.where()).read_bytes())
    return SDK(service_account_private_key_file_name=str(KEY_FILE),
               service_account_public_key_id=os.environ["NEBIUS_KEY_ID"],
               service_account_id=os.environ["NEBIUS_SERVICE_ACCOUNT_ID"], **extra)


async def find(service, project, name):
    """The resource called `name` in the project, or None."""
    from nebius.aio.service_error import RequestError
    from nebius.api.nebius.common.v1 import GetByNameRequest
    try:
        return await service.get_by_name(GetByNameRequest(parent_id=project, name=name))
    except RequestError as e:
        if "NOT_FOUND" in str(e) or "not found" in str(e).lower():
            return None
        raise


async def region_project(s, project, region):
    """The tenant's default project in another region (Nebius makes one per region)."""
    from nebius.api.nebius.iam.v1 import ProjectServiceClient, GetProjectRequest, ListProjectsRequest
    svc = ProjectServiceClient(s)
    tenant = (await svc.get(GetProjectRequest(id=project))).metadata.parent_id
    for it in (await svc.list(ListProjectsRequest(parent_id=tenant, page_size=100))).items:
        if it.metadata.name == f"default-project-{region}":
            print(f"using project {it.metadata.id} ({it.metadata.name})")
            return it.metadata.id
    sys.exit(f"no default project in {region}")


def yes_or_stop(args, what):
    if not args.yes:
        sys.exit(f"Not done: {what} costs money. Ask the owner, then run again with --yes.")


async def check(s, project, args):
    from nebius.api.nebius.iam.v1 import ProjectServiceClient, GetProjectRequest
    from nebius.api.nebius.quotas.v1 import QuotaAllowanceServiceClient, ListQuotaAllowancesRequest
    from nebius.api.nebius.compute.v1 import PlatformServiceClient, ListPlatformsRequest
    p = await ProjectServiceClient(s).get(GetProjectRequest(id=project))
    tenant, region = p.metadata.parent_id, p.status.region if hasattr(p.status, "region") else ""
    print(f"signed in; project {project} ({p.metadata.name}) in tenant {tenant}, region {region or os.environ.get('NEBIUS_REGION')}")
    rows, token = [], ""
    while True:
        r = await QuotaAllowanceServiceClient(s).list(ListQuotaAllowancesRequest(parent_id=tenant, page_size=1000, page_token=token))
        rows += list(r.items)
        token = r.next_page_token
        if not token:
            break
    gpu = [q for q in rows if "gpu" in q.metadata.name.lower()]
    print(f"\nGPU quotas ({len(gpu)} of {len(rows)} quotas):")
    for q in sorted(gpu, key=lambda q: (q.metadata.name, q.spec.region)):
        print(f"  {q.metadata.name:45s} {q.spec.region:14s} limit {q.spec.limit!s:>5}  in use {q.status.usage!s:>5}  "
              f"state {q.status.state.name}")
    platforms = await PlatformServiceClient(s).list(ListPlatformsRequest(parent_id=project, page_size=100))
    print("\nGPU platforms and their presets:")
    for pl in platforms.items:
        if "gpu" not in pl.metadata.name:
            continue
        presets = [pr.name for pr in pl.spec.presets]
        print(f"  {pl.metadata.name}: {', '.join(presets)}")
    for gpu, (platform, preset) in GPUS.items():
        found = [pl for pl in platforms.items if pl.metadata.name == platform]
        if not found:
            print(f"WARNING: platform {platform} is not offered to this project")
        elif preset not in [pr.name for pr in found[0].spec.presets]:
            print(f"WARNING: preset {preset} is not one of {platform}'s presets; change GPUS in this file")
        else:
            print(f"--gpu {gpu}: {platform} with {preset} is offered to this project")


async def prices(s, project, args):
    """Today's spot market price per GPU-hour for each GPU platform (free)."""
    from nebius.api.nebius.billing.v1alpha1 import SpotPriceServiceClient, ListSpotPricesRequest
    items, token = [], ""
    while True:
        r = await SpotPriceServiceClient(s).list(ListSpotPricesRequest(page_size=100, page_token=token))
        items += list(r.items)
        token = r.next_page_token
        if not token:
            break
    region = os.environ.get("NEBIUS_REGION", "us-central1")
    print(f"spot prices (taken {r.snapshot_time}):")
    for it in sorted(items, key=lambda i: (i.region != region, i.region, i.compute_instance.platform)):
        if it.compute_instance.platform.startswith("gpu"):
            print(f"  {it.region:12s} {it.compute_instance.platform:16s} ${float(it.price.value):.2f} per {it.price.unit_title}"
                  f"  (8 GPUs: ${8 * float(it.price.value):.2f} an hour)")


async def availability(s, project, args):
    """Whether GPU servers can be started now, per region, platform and size: spot, regular and reserved (free).
    'available' is the number that could start immediately, already limited by the account's quota."""
    from nebius.api.nebius.iam.v1 import ProjectServiceClient, GetProjectRequest
    from nebius.api.nebius.capacity.v1 import ResourceAdviceServiceClient, ListResourceAdviceRequest
    tenant = (await ProjectServiceClient(s).get(GetProjectRequest(id=project))).metadata.parent_id
    items, token = [], ""
    while True:
        r = await ResourceAdviceServiceClient(s).list(ListResourceAdviceRequest(parent_id=tenant, page_size=100, page_token=token))
        items += list(r.items)
        token = r.next_page_token
        if not token:
            break

    def show(a):
        level = a.availability_level.name.replace("AVAILABILITY_LEVEL_", "").lower() if a.availability_level else "?"
        return f"{level:>8s} ({a.available} of quota {a.limit})"
    print(f"{'region / fabric':28s} {'platform':16s} {'size':22s} {'spot':>24s} {'regular':>24s}")
    for it in sorted(items, key=lambda i: (i.spec.region, i.spec.compute_instance.platform, i.spec.compute_instance.preset.name)):
        ci = it.spec.compute_instance
        if not ci.platform.startswith("gpu") or not ci.preset.name.startswith("8gpu"):
            continue
        print(f"{it.spec.region + ' ' + it.spec.fabric:28s} {ci.platform:16s} {ci.preset.name:22s} "
              f"{show(it.status.preemptible):>24s} {show(it.status.on_demand):>24s}")


async def status(s, project, args):
    from nebius.api.nebius.compute.v1 import (InstanceServiceClient, ListInstancesRequest, DiskServiceClient,
                                              ListDisksRequest)
    inst = await InstanceServiceClient(s).list(ListInstancesRequest(parent_id=project, page_size=100))
    disks = await DiskServiceClient(s).list(ListDisksRequest(parent_id=project, page_size=100))
    print("servers:" if inst.items else "servers: none")
    for i in inst.items:
        ips = [n.public_ip_address.address for n in i.status.network_interfaces if n.public_ip_address]
        spot = "spot" if i.spec.preemptible else "regular"
        print(f"  {i.metadata.name}: {i.status.state.name} ({spot}, {i.spec.resources.platform} {i.spec.resources.preset}) "
              f"public address {', '.join(ips) or 'none'}")
    print("disks:" if disks.items else "disks: none")
    for d in disks.items:
        print(f"  {d.metadata.name}: {d.status.state.name}, {d.spec.size_gibibytes or d.status.size_bytes // 2**30} GiB "
              f"{d.spec.type.name}")


async def price(s, project, args):
    """A billing pricing policy: the most to pay per GPU-hour on spot. Above it the server is stopped."""
    yes_or_stop(args, "setting a spot price limit")
    from nebius.api.nebius.billing.v1 import (PricingPolicyServiceClient, PricingPolicy, PricingPolicySpec,
                                              ComputeInstanceSpec, ComputeInstanceSpecV1, PricingMethod, MaxPriceV1,
                                              CreatePricingPolicyRequest,
                                              UpdatePricingPolicyRequest)
    from nebius.api.nebius.common.v1 import ResourceMetadata
    svc = PricingPolicyServiceClient(s)
    spec = PricingPolicySpec(compute_instance_spec=ComputeInstanceSpec(v1=ComputeInstanceSpecV1(platform=PLATFORM)),
                             pricing=PricingMethod(max_price_v1=MaxPriceV1(max_price=f"{args.max:.3f}")))
    old = await find(svc, project, POLICY)
    if old:
        op = await svc.update(UpdatePricingPolicyRequest(metadata=old.metadata, spec=spec))
    else:
        op = await svc.create(CreatePricingPolicyRequest(metadata=ResourceMetadata(parent_id=project, name=POLICY), spec=spec))
    await op.wait()
    print(f"spot price limit set: at most ${args.max:.3f} per GPU-hour (${8 * args.max:.2f} an hour for 8 GPUs)")


async def delete_price(s, project, args):
    """Removes the spot price limit of --gpu (nothing is billed for it; this just leaves the project clean)."""
    yes_or_stop(args, "deleting the price limit")
    from nebius.api.nebius.billing.v1 import PricingPolicyServiceClient, DeletePricingPolicyRequest
    svc = PricingPolicyServiceClient(s)
    old = await find(svc, project, POLICY)
    if old:
        await (await svc.delete(DeletePricingPolicyRequest(id=old.metadata.id))).wait()
    print(f"price limit {POLICY}: " + ("deleted" if old else "none"))


async def create_disk(s, project, args):
    yes_or_stop(args, "a data disk")
    from nebius.api.nebius.compute.v1 import DiskServiceClient, CreateDiskRequest, DiskSpec
    from nebius.api.nebius.common.v1 import ResourceMetadata
    svc = DiskServiceClient(s)
    if await find(svc, project, DISK):
        print(f"{DISK} already exists")
        return
    op = await svc.create(CreateDiskRequest(metadata=ResourceMetadata(parent_id=project, name=DISK),
                                            spec=DiskSpec(size_gibibytes=args.gb, type=DiskSpec.DiskType.NETWORK_SSD)))
    await op.wait()
    print(f"created {DISK}: {args.gb} GiB network SSD")


def ssh_key():
    if not SSH_KEY.exists():
        SSH_KEY.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "slingergpt-nano", "-f", str(SSH_KEY)], check=True)
    return SSH_KEY.with_suffix(".pub").read_text().strip()


CLOUD_INIT = """#cloud-config
users:
  - name: slinger
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
    ssh_authorized_keys:
      - {key}
runcmd:
  - [bash, -c, "dev=/dev/disk/by-id/virtio-data; for i in $(seq 60); do [ -e $dev ] && break; sleep 2; done; blkid $dev || mkfs.ext4 -q -L data $dev; mkdir -p /data; grep -q ' /data ' /etc/fstab || echo \\"$dev /data ext4 defaults,nofail 0 2\\" >> /etc/fstab; mount -a; chown slinger:slinger /data"]
  - [bash, -c, "apt-get update -q && apt-get install -y -q tmux htop"]
"""


async def create_server(s, project, args):
    yes_or_stop(args, f"an 8x {args.gpu.upper()} spot server")
    from nebius.api.nebius.compute.v1 import (
        InstanceServiceClient, CreateInstanceRequest, InstanceSpec, ResourcesSpec, AttachedDiskSpec, ExistingDisk,
        NetworkInterfaceSpec, IPAddress, PublicIPAddress, PreemptibleSpec, SpotPricingPolicySpec, FollowsSpotPriceSpec,
        DiskServiceClient, CreateDiskRequest, DiskSpec, InstanceRecoveryPolicy)
    from nebius.api.nebius.vpc.v1 import SubnetServiceClient, ListSubnetsRequest
    from nebius.api.nebius.billing.v1 import PricingPolicyServiceClient
    from nebius.api.nebius.common.v1 import ResourceMetadata
    inst, disks = InstanceServiceClient(s), DiskServiceClient(s)
    if await find(inst, project, NAME):
        sys.exit(f"{NAME} already exists: use start, or delete-server first")
    data = await find(disks, project, DISK)
    if not data:
        sys.exit(f"no data disk yet: run create-disk first")
    boot = await find(disks, project, BOOT)
    if boot is None:
        from nebius.api.nebius.compute.v1 import ImageServiceClient, ListPublicRequest
        region = os.environ.get("NEBIUS_REGION", "us-central1")
        images = (await ImageServiceClient(s).list_public(ListPublicRequest(region=region, page_size=200))).items
        family = next((f for f in IMAGE_FAMILIES if any(i.spec.image_family == f for i in images)), None)
        if family is None:
            sys.exit(f"no Ubuntu image with CUDA in {region}: {sorted({i.spec.image_family for i in images})}")
        image = max((i for i in images if i.spec.image_family == family), key=lambda i: i.metadata.created_at)
        print(f"boot disk from {family} ({image.metadata.id})")
        op = await disks.create(CreateDiskRequest(
            metadata=ResourceMetadata(parent_id=project, name=BOOT),
            spec=DiskSpec(size_gibibytes=200, type=DiskSpec.DiskType.NETWORK_SSD, source_image_id=image.metadata.id)))
        await op.wait()
        boot = await find(disks, project, BOOT)
    subnets = await SubnetServiceClient(s).list(ListSubnetsRequest(parent_id=project, page_size=10))
    if not subnets.items:
        sys.exit("the project has no subnet; make the default network in the console first")
    policy = await find(PricingPolicyServiceClient(s), project, POLICY)
    pricing = dict(spot_pricing_policy=SpotPricingPolicySpec(id=policy.metadata.id)) if policy else \
        dict(follows_spot_price=FollowsSpotPriceSpec())
    if not policy:
        print("note: no spot price limit set (`price`), so the server pays the market price")
    spec = InstanceSpec(
        resources=ResourcesSpec(platform=PLATFORM, preset=PRESET),
        boot_disk=AttachedDiskSpec(attach_mode=AttachedDiskSpec.AttachMode.READ_WRITE, existing_disk=ExistingDisk(id=boot.metadata.id)),
        secondary_disks=[AttachedDiskSpec(attach_mode=AttachedDiskSpec.AttachMode.READ_WRITE,
                                          existing_disk=ExistingDisk(id=data.metadata.id), device_id="data")],
        network_interfaces=[NetworkInterfaceSpec(subnet_id=subnets.items[0].metadata.id, name="eth0",
                                                 ip_address=IPAddress(), public_ip_address=PublicIPAddress())],
        cloud_init_user_data=CLOUD_INIT.format(key=ssh_key()),
        recovery_policy=InstanceRecoveryPolicy.FAIL,   # the only policy Nebius allows for a spot server
        preemptible=PreemptibleSpec(on_preemption=PreemptibleSpec.PreemptionPolicy.STOP), **pricing)
    op = await inst.create(CreateInstanceRequest(metadata=ResourceMetadata(parent_id=project, name=NAME), spec=spec))
    await op.wait()
    print(f"created {NAME}; it starts in a few minutes. `status` shows its address, `ssh` the login command.")


async def power(s, project, args, on):
    yes_or_stop(args, "starting the server" if on else "stopping the server")
    from nebius.api.nebius.compute.v1 import (InstanceServiceClient, StartInstanceRequest,
                                              StopInstanceRequest)
    svc = InstanceServiceClient(s)
    i = await find(svc, project, NAME)
    if not i:
        sys.exit(f"{NAME} does not exist")
    op = await (svc.start(StartInstanceRequest(id=i.metadata.id)) if on else svc.stop(StopInstanceRequest(id=i.metadata.id)))
    await op.wait()
    print(f"{NAME} {'started' if on else 'stopped (the data disk keeps everything; it still costs money each day)'}")


async def delete(s, project, args, what):
    yes_or_stop(args, f"deleting the {what}")
    from nebius.api.nebius.compute.v1 import (InstanceServiceClient, DeleteInstanceRequest,
                                              DiskServiceClient, DeleteDiskRequest)
    if what == "server":
        svc = InstanceServiceClient(s)
        i = await find(svc, project, NAME)
        if i:
            await (await svc.delete(DeleteInstanceRequest(id=i.metadata.id))).wait()
        names = [BOOT]
    else:
        names = [DISK]
    svc = DiskServiceClient(s)
    for n in names:
        d = await find(svc, project, n)
        if d:
            await (await svc.delete(DeleteDiskRequest(id=d.metadata.id))).wait()
    print(f"deleted the {what}" + (" (the data disk is kept)" if what == "server" else ""))


def bucket_name(project):
    return f"slingergpt-nano-{project.split('-')[-1]}"   # bucket names are shared by everyone: the project id keeps it ours


async def create_bucket(s, project, args):
    """Nebius storage for copies of the model (the owner's choice, 18 November), and an access key for it."""
    yes_or_stop(args, "a storage bucket (paid by the GB stored)")
    from nebius.api.nebius.storage.v1 import BucketServiceClient, CreateBucketRequest, BucketSpec
    from nebius.api.nebius.iam.v2 import (AccessKeyServiceClient, CreateAccessKeyRequest, AccessKeySpec,
                                          SecretDeliveryMode, GetAccessKeySecretRequest)
    from nebius.api.nebius.iam.v1 import Account
    from nebius.api.nebius.common.v1 import ResourceMetadata
    svc, name = BucketServiceClient(s), bucket_name(project)
    if await find(svc, project, name):
        print(f"bucket {name} already exists")
    else:
        await (await svc.create(CreateBucketRequest(metadata=ResourceMetadata(parent_id=project, name=name),
                                                    spec=BucketSpec()))).wait()
        print(f"created bucket {name}")
    if STORAGE_KEY.exists():
        print(f"access key already saved in {STORAGE_KEY}")
        return
    keys = AccessKeyServiceClient(s)
    op = await keys.create(CreateAccessKeyRequest(
        metadata=ResourceMetadata(parent_id=project, name="slingergpt-nano-storage"),
        spec=AccessKeySpec(account=Account(service_account=Account.ServiceAccount(id=os.environ["NEBIUS_SERVICE_ACCOUNT_ID"])),
                           description="SlingerGPT nano: model copies", secret_delivery_mode=SecretDeliveryMode.INLINE)))
    await op.wait()
    secret = await keys.get_secret(GetAccessKeySecretRequest(id=op.resource_id))
    STORAGE_KEY.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(STORAGE_KEY, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"aws_access_key_id": secret.aws_access_key_id, "secret": secret.secret, "bucket": name}, f)
    print(f"access key saved in {STORAGE_KEY} (only this user can read it)")


def s3():
    import boto3
    k = json.loads(STORAGE_KEY.read_text())
    region = os.environ.get("NEBIUS_REGION", "us-central1")
    return boto3.client("s3", endpoint_url=f"https://storage.{region}.nebius.cloud", region_name=region,
                        aws_access_key_id=k["aws_access_key_id"], aws_secret_access_key=k["secret"]), k["bucket"]


async def bucket(s, project, args):
    """What is in the storage (free)."""
    client, name = s3()
    items = client.list_objects_v2(Bucket=name).get("Contents", [])
    print(f"bucket {name}: {len(items)} files" + ("" if items else " (empty)"))
    for o in sorted(items, key=lambda o: o["LastModified"]):
        print(f"  {o['Key']:50s} {o['Size'] / 1e9:7.2f} GB  {o['LastModified']:%Y-%m-%d %H:%M} UTC")


async def download(s, project, args):
    """The newest model copy (or --file), with its word-piece list, into --to: no server needed."""
    client, name = s3()
    items = client.list_objects_v2(Bucket=name).get("Contents", [])
    pick = [o for o in items if o["Key"].endswith(args.file or "/latest.pt")]
    if not pick:
        sys.exit(f"nothing called {args.file or 'latest.pt'} in {name} yet")
    newest = max(pick, key=lambda o: o["LastModified"])
    run = newest["Key"].split("/")[0]
    to = Path(args.to)
    to.mkdir(parents=True, exist_ok=True)
    for key in (newest["Key"], f"{run}/tokenizer.json"):
        client.download_file(name, key, str(to / key.replace("/", "_")))
        print(f"downloaded {key} -> {to / key.replace('/', '_')}")


async def send_keys(s, project, args):
    """The storage key to the server (scp, over the SSH key made by create-server), for the trainer's copies."""
    from nebius.api.nebius.compute.v1 import InstanceServiceClient
    i = await find(InstanceServiceClient(s), project, NAME)
    ips = [n.public_ip_address.address.split("/")[0] for n in i.status.network_interfaces if n.public_ip_address] if i else []
    if not ips:
        sys.exit(f"{NAME} is not running")
    target = f"slinger@{ips[0]}"
    opts = ["-i", str(SSH_KEY), "-o", "StrictHostKeyChecking=accept-new"]
    subprocess.run(["ssh", *opts, target, "mkdir -p ~/.nebius && chmod 700 ~/.nebius"], check=True)
    subprocess.run(["scp", *opts, str(STORAGE_KEY), f"{target}:.nebius/{STORAGE_KEY.name}"], check=True)
    subprocess.run(["ssh", *opts, target, f"chmod 600 ~/.nebius/{STORAGE_KEY.name}"], check=True)
    print(f"storage key copied to the server; train with --bucket {json.loads(STORAGE_KEY.read_text())['bucket']}")


async def ssh(s, project, args):
    from nebius.api.nebius.compute.v1 import InstanceServiceClient
    i = await find(InstanceServiceClient(s), project, NAME)
    if not i:
        sys.exit(f"{NAME} does not exist")
    ips = [n.public_ip_address.address.split("/")[0] for n in i.status.network_interfaces if n.public_ip_address]
    print(f"ssh -i {SSH_KEY} -o StrictHostKeyChecking=accept-new slinger@{ips[0] if ips else '?'}")


SERVER_ROOT, RUNS = "/data/llm-demo", "/data/runs"   # the code; checkpoints and logs (train_nano.py --out /data/runs --logs /data/runs/logs)


def server_ip(i):
    ips = [n.public_ip_address.address.split("/")[0] for n in i.status.network_interfaces if n.public_ip_address]
    return ips[0] if ips else None


def remote(ip, command):
    return subprocess.run(["ssh", "-i", str(SSH_KEY), "-o", "StrictHostKeyChecking=accept-new", f"slinger@{ip}", command],
                          capture_output=True, text=True)


def save_and_download(ip, run):
    """(owner, 2 Dec: "before stopping make sure to save everything and download the last model checkpoint") Asks the
    training to save and pause (its pause file), waits for it to finish, then copies the logs and the last checkpoint
    to the laptop: research/nano/cloud_test/<time>_logs.tgz and models/<run>.ckpt. Returns True if both arrived."""
    import time
    if remote(ip, "pgrep -f 'train_nano.py' >/dev/null").returncode == 0:
        remote(ip, f"touch {RUNS}/{run}.ckpt.pause")
        print(f"asked the training to save and pause ({run})", flush=True)
        for _ in range(90):   # up to 15 minutes
            if remote(ip, "pgrep -f 'train_nano.py' >/dev/null").returncode != 0:
                break
            time.sleep(10)
        else:
            print("WARNING: the training did not stop within 15 minutes; copying what is there", flush=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    local_logs = Path(__file__).resolve().parent / "cloud_test" / f"{stamp}_logs.tgz"
    local_logs.parent.mkdir(parents=True, exist_ok=True)
    remote(ip, f"cd /data && tar czf /data/test_logs.tgz --ignore-failed-read runs/logs llm-demo/research/nano/cloud_test 2>/dev/null")
    opts = ["-i", str(SSH_KEY), "-o", "StrictHostKeyChecking=accept-new"]
    ok_logs = subprocess.run(["scp", *opts, f"slinger@{ip}:/data/test_logs.tgz", str(local_logs)]).returncode == 0
    ckpt = Path(__file__).resolve().parents[2] / "models" / f"{run}.ckpt"
    ok_ckpt = subprocess.run(["scp", *opts, f"slinger@{ip}:{RUNS}/{run}.ckpt", str(ckpt)]).returncode == 0
    print(f"logs -> {local_logs}: {'copied' if ok_logs else 'FAILED'}; checkpoint -> {ckpt}: {'copied' if ok_ckpt else 'FAILED'}")
    return ok_logs and ok_ckpt


async def spot_price(s, region):
    """Today's spot price per GPU-hour of this server's platform in the region, or None."""
    from nebius.api.nebius.billing.v1alpha1 import SpotPriceServiceClient, ListSpotPricesRequest
    items, token = [], ""
    while True:
        r = await SpotPriceServiceClient(s).list(ListSpotPricesRequest(page_size=100, page_token=token))
        items += list(r.items)
        token = r.next_page_token
        if not token:
            break
    found = [float(it.price.value) for it in items if it.region == region and it.compute_instance.platform == PLATFORM]
    return found[0] if found else None


def spent_so_far(created, state, updated, rate, now=None):
    """(hours, dollars): the server's GPU time from creation (billing starts at RUNNING, so this is a little high) to
    now, or to its last change if stopped, times 8 GPUs times the price per GPU-hour. Disks are not included."""
    from datetime import datetime, timezone
    now = now or datetime.now(timezone.utc)
    end = updated if state in ("STOPPED", "STOPPING", "DELETING") else now
    hours = max(0.0, (end - created).total_seconds() / 3600)
    return hours, hours * 8 * rate


async def cost(s, project, args):
    """Spending so far, as an estimate (the bill itself is only on the console's Billing page). With --limit: when the
    limit is --margin minutes away, the training saves, the logs and the last checkpoint are downloaded, then the
    server is stopped (the disk keeps everything). With --watch N: checks every N minutes."""
    import time
    from datetime import datetime
    from nebius.api.nebius.compute.v1 import InstanceServiceClient
    region = os.environ.get("NEBIUS_REGION", "us-central1")
    while True:
        i = await find(InstanceServiceClient(s), project, NAME)
        if not i:
            print(f"{time.strftime('%H:%M:%S')} no server {NAME}: no GPU time is being paid for")
            return
        rate = await spot_price(s, region) or args.max
        state = i.status.state.name
        since = datetime.strptime(args.since, "%Y-%m-%d %H:%M").astimezone() if args.since else i.metadata.created_at
        hours, dollars = spent_so_far(since, state, i.metadata.updated_at, rate)
        print(f"{time.strftime('%H:%M:%S')} {NAME} {state}: {hours:.2f} h x 8 GPUs x ${rate:.2f} = about ${dollars:.2f} "
              f"so far (disks not included)" + (f"; limit ${args.limit:.2f}" if args.limit else ""), flush=True)
        if args.limit and state == "RUNNING" and dollars + 8 * rate * args.margin / 60 >= args.limit:
            print(f"the limit is {args.margin} minutes away: saving, downloading, then stopping the server", flush=True)
            ip = server_ip(i)
            if not save_and_download(ip, args.run):
                print("WARNING: not everything was copied; stopping anyway (the data disk keeps it all)")
            await power(s, project, argparse.Namespace(yes=True), on=False)   # the owner's limit is the yes
            return
        if not args.watch:
            return
        await asyncio.sleep(args.watch * 60)


async def save(s, project, args):
    """Save and download without stopping (before the end-of-test delete)."""
    from nebius.api.nebius.compute.v1 import InstanceServiceClient
    i = await find(InstanceServiceClient(s), project, NAME)
    if not i or not server_ip(i):
        sys.exit(f"{NAME} is not running")
    sys.exit(0 if save_and_download(server_ip(i), args.run) else 1)


async def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["check", "prices", "availability", "status", "price", "create-bucket", "bucket", "download", "send-keys", "create-disk", "create-server", "start", "stop",
                                    "delete-server", "delete-disk", "ssh", "cost", "save", "delete-price"])
    p.add_argument("--limit", type=float, default=0.0, help="cost: the owner's spending limit in US dollars")
    p.add_argument("--margin", type=float, default=15.0, help="cost: act this many minutes of spending before the limit")
    p.add_argument("--watch", type=float, default=0.0, help="cost: check again every this many minutes")
    p.add_argument("--run", default="nano_test", help="cost/save: the training run's name (its checkpoint and pause file)")
    p.add_argument("--since", default="", help="cost: count GPU time from this local time, \"YYYY-MM-DD HH:MM\" (when the server first ran; default: its creation)")
    p.add_argument("--yes", action="store_true", help="the owner said yes to what this costs")
    p.add_argument("--gb", type=int, default=1000, help="data disk size (owner: 1 TB is enough)")
    p.add_argument("--to", default="models", help="download: the folder to put the model in")
    p.add_argument("--file", default="", help="download: a file name in the bucket, e.g. 50B.pt (default: the newest latest.pt)")
    p.add_argument("--max", type=float, default=0.0,
                   help="price: the most to pay per GPU-hour in US dollars (default: the owner's limit for --gpu)")
    p.add_argument("--gpu", choices=sorted(GPUS), default="b200", help="which 8-GPU server (price and create-server)")
    p.add_argument("--region", default="", help="another region's default project (e.g. us-north1 for B300 spot); "
                                                  "the disk, bucket and server all live in that region")
    args = p.parse_args()
    global PLATFORM, PRESET, POLICY
    PLATFORM, PRESET = GPUS[args.gpu]
    POLICY = f"slingergpt-nano-spot-{args.gpu}"
    args.max = args.max or {"b200": 3.00, "b200a": 3.00, "rtx6000a": 2.00, "rtx6000": 2.00, "h200": 2.20}.get(args.gpu, 0.0)   # owner, 18 November: the day's spot price
    if not args.max:
        sys.exit(f"no price limit agreed with the owner for --gpu {args.gpu}: ask, then pass --max") if args.what == "price" else None
    project = credentials()
    s = sdk()
    if args.region and args.region != os.environ.get("NEBIUS_REGION"):
        project = await region_project(s, project, args.region)
        os.environ["NEBIUS_REGION"] = args.region   # the storage address follows the region
    try:
        await {"check": check, "prices": prices, "availability": availability, "status": status, "create-bucket": create_bucket, "bucket": bucket,
               "download": download, "send-keys": send_keys, "price": price, "create-disk": create_disk, "create-server": create_server,
               "start": lambda *a: power(*a, on=True), "stop": lambda *a: power(*a, on=False),
               "delete-server": lambda *a: delete(*a, what="server"), "delete-disk": lambda *a: delete(*a, what="disk"),
               "ssh": ssh, "cost": cost, "save": save, "delete-price": delete_price}[args.what](s, project, args)
    finally:
        await s.close()


if __name__ == "__main__":
    asyncio.run(main())
