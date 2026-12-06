"""Create (or reuse) the network and the CPU VM for the study on Oracle Cloud.

The free-trial account caps all VMs together at about 12 OCPUs (larger launches
fail with "resource creation limit reached"), so this makes one 12-OCPU E5 VM
for the MD22 leg. After an upgrade to Pay As You Go, list more VMs in VMS.

  python oci_cloud/provision.py up        # network + VMs; writes oci_cloud/state.json
  python oci_cloud/provision.py status
  python oci_cloud/provision.py down      # terminate the VMs (boot volumes deleted)

Reads ~/.oci/config (never the key itself). SSH is allowed only from MY_IP.
Each VM installs the desktop's JAX/optax versions at boot and downloads the
data, checking the MD17 files against the desktop copies' SHA-256.
"""
import base64
import json
from pathlib import Path
import sys
import time

import oci

HERE = Path(__file__).resolve().parent
STATE = HERE / "state.json"
SSH_PUB = Path.home() / ".ssh" / "oci_lgnn.pub"
MY_IP = sys.argv[2] if len(sys.argv) > 2 else None
VMS = [("lgnn-md22", "VM.Standard.E5.Flex", 12, 0)]
MEMORY_GB = (24, 16)  # tried in order; the trial refuses some sizes
RETRY_MINUTES = 180  # the trial also limits launches per time window

CLOUD_INIT = r"""#!/bin/bash
set -x
exec > /var/log/lgnn-setup.log 2>&1
apt-get update -y && apt-get install -y python3-venv python3-pip
sudo -u ubuntu -H bash <<'EOS'
set -x
cd /home/ubuntu
python3 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q jax==0.12.1 jaxlib==0.12.1 optax==0.2.9 numpy==2.5.5 scipy==1.18.1 \
  || venv/bin/pip install -q jax optax numpy scipy
mkdir -p data out code
cd data
for f in md17_ethanol md17_aspirin md22_Ac-Ala3-NHMe; do
  for i in 1 2 3 4 5; do curl -sSfL -o $f.npz http://www.quantum-machine.org/gdml/data/npz/$f.npz && break; sleep 30; done
done
echo "cfb7dbace0401f375556d2cc4802217bb5fa13db991d090f0a78c5277dcdbd8a  md17_ethanol.npz" > sums
echo "af4ce531bf8cf07610c0bd876cb5b321f3c301d2365720967d98d45e1db1f748  md17_aspirin.npz" >> sums
sha256sum -c sums > ../data_check.txt 2>&1 && touch ../READY || touch ../DATA_MISMATCH
EOS
"""


def clients():
    config = oci.config.from_file()
    return (config, oci.core.VirtualNetworkClient(config), oci.core.ComputeClient(config),
            oci.identity.IdentityClient(config))


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(state):
    STATE.write_text(json.dumps(state, indent=2))


def network(config, net, state):
    tenancy = config["tenancy"]
    if state.get("subnet"):
        return state
    vcn = net.create_vcn(oci.core.models.CreateVcnDetails(
        compartment_id=tenancy, cidr_blocks=["10.0.0.0/16"], display_name="lgnn-vcn", dns_label="lgnn")).data
    oci.wait_until(net, net.get_vcn(vcn.id), "lifecycle_state", "AVAILABLE")
    igw = net.create_internet_gateway(oci.core.models.CreateInternetGatewayDetails(
        compartment_id=tenancy, vcn_id=vcn.id, is_enabled=True, display_name="lgnn-igw")).data
    oci.wait_until(net, net.get_internet_gateway(igw.id), "lifecycle_state", "AVAILABLE")
    route = net.create_route_table(oci.core.models.CreateRouteTableDetails(
        compartment_id=tenancy, vcn_id=vcn.id, display_name="lgnn-routes",
        route_rules=[oci.core.models.RouteRule(destination="0.0.0.0/0", destination_type="CIDR_BLOCK",
                                               network_entity_id=igw.id)])).data
    seclist = net.create_security_list(oci.core.models.CreateSecurityListDetails(
        compartment_id=tenancy, vcn_id=vcn.id, display_name="lgnn-ssh-from-desktop",
        egress_security_rules=[oci.core.models.EgressSecurityRule(destination="0.0.0.0/0", protocol="all")],
        ingress_security_rules=[oci.core.models.IngressSecurityRule(
            source=f"{MY_IP}/32", protocol="6",
            tcp_options=oci.core.models.TcpOptions(destination_port_range=oci.core.models.PortRange(min=22, max=22)))]
    )).data
    for obj, getter in ((route, net.get_route_table), (seclist, net.get_security_list)):
        oci.wait_until(net, getter(obj.id), "lifecycle_state", "AVAILABLE")
    subnet = net.create_subnet(oci.core.models.CreateSubnetDetails(
        compartment_id=tenancy, vcn_id=vcn.id, cidr_block="10.0.0.0/24", display_name="lgnn-public",
        dns_label="pub", route_table_id=route.id, security_list_ids=[seclist.id])).data
    oci.wait_until(net, net.get_subnet(subnet.id), "lifecycle_state", "AVAILABLE")
    state.update(vcn=vcn.id, igw=igw.id, route=route.id, seclist=seclist.id, subnet=subnet.id, my_ip=MY_IP)
    save(state)
    return state


def ubuntu_image(compute, tenancy, shape):
    images = compute.list_images(tenancy, operating_system="Canonical Ubuntu", operating_system_version="24.04",
                                 shape=shape, sort_by="TIMECREATED", sort_order="DESC").data
    images = [i for i in images if "aarch64" not in i.display_name and "GPU" not in i.display_name
              and "Minimal" not in i.display_name]
    return images[0]


def up():
    if not MY_IP:
        sys.exit("usage: provision.py up <this PC's public IP>")
    config, net, compute, identity = clients()
    tenancy = config["tenancy"]
    state = network(config, net, load())
    ads = [a.name for a in identity.list_availability_domains(tenancy).data]
    state.setdefault("vms", {})
    user_data = base64.b64encode(CLOUD_INIT.encode()).decode()
    for name, shape, ocpus, ad in VMS:
        if name in state["vms"]:
            continue
        image = ubuntu_image(compute, tenancy, shape)
        inst, deadline = None, time.time() + RETRY_MINUTES * 60
        while inst is None and time.time() < deadline:
            for memory in MEMORY_GB:
                details = oci.core.models.LaunchInstanceDetails(
                    compartment_id=tenancy, availability_domain=ads[ad], display_name=name, shape=shape,
                    shape_config=oci.core.models.LaunchInstanceShapeConfigDetails(ocpus=ocpus, memory_in_gbs=memory),
                    source_details=oci.core.models.InstanceSourceViaImageDetails(image_id=image.id,
                                                                                 boot_volume_size_in_gbs=50),
                    create_vnic_details=oci.core.models.CreateVnicDetails(subnet_id=state["subnet"],
                                                                          assign_public_ip=True),
                    metadata={"ssh_authorized_keys": SSH_PUB.read_text().strip(), "user_data": user_data})
                try:
                    inst = compute.launch_instance(details).data
                    print(f"{name}: launched with {memory} GB", flush=True)
                    break
                except oci.exceptions.ServiceError as e:
                    print(f"{time.strftime('%H:%M')} {name} {ocpus} OCPU {memory} GB: {e.code}", flush=True)
                    time.sleep(60)
            if inst is None:
                time.sleep(240)
        if inst is None:
            print(f"{name}: gave up after {RETRY_MINUTES} minutes")
            continue
        state["vms"][name] = {"id": inst.id, "shape": shape, "ocpus": ocpus, "ad": ads[ad], "image": image.display_name}
        save(state)
        print(f"{name}: launching {shape} {ocpus} OCPU in {ads[ad]} ({image.display_name})", flush=True)
    for name, vm in state["vms"].items():
        inst = oci.wait_until(compute, compute.get_instance(vm["id"]), "lifecycle_state", "RUNNING",
                              max_wait_seconds=900).data
        vnic = compute.list_vnic_attachments(tenancy, instance_id=inst.id).data[0]
        vm["ip"] = net.get_vnic(vnic.vnic_id).data.public_ip
        print(f"{name}: RUNNING at {vm['ip']}", flush=True)
    save(state)


def status():
    config, net, compute, _ = clients()
    for name, vm in load().get("vms", {}).items():
        print(name, compute.get_instance(vm["id"]).data.lifecycle_state, vm.get("ip"))


def down():
    config, net, compute, _ = clients()
    state = load()
    for name, vm in state.get("vms", {}).items():
        compute.terminate_instance(vm["id"], preserve_boot_volume=False)
        print(name, "terminating")
    state["vms"] = {}
    save(state)


if __name__ == "__main__":
    {"up": up, "status": status, "down": down}[sys.argv[1]]()
