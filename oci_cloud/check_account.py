"""Check what this Oracle Cloud account can launch for the study (read-only).

Reads ~/.oci/config (written by you; this script never reads or prints the key).
Prints the home region, availability domains, and the service limits and current
availability of the shapes that suit this workload: AMD E4/E5 Flex CPUs (float64,
identical numerics to the desktop study) and the GPU shapes.
"""
import oci

SHAPES = ("standard-e5-core-count", "standard-e4-core-count", "standard-e3-core-ad-count",
          "standard3-core-count", "gpu-a10-count", "gpu3-count", "gpu2-count", "gpu4-count",
          "gpu-l40s-count", "gpu-h100-count", "gpu-a100-v2-count")


def main():
    config = oci.config.from_file()
    oci.config.validate_config(config)
    tenancy = config["tenancy"]
    identity = oci.identity.IdentityClient(config)
    print("Region in config:", config["region"])
    home = [r.region_name for r in identity.list_region_subscriptions(tenancy).data if r.is_home_region]
    print("Home region:", home)
    ads = [a.name for a in identity.list_availability_domains(tenancy).data]
    print("Availability domains:", ads)
    limits = oci.limits.LimitsClient(config)
    values = oci.pagination.list_call_get_all_results(limits.list_limit_values, tenancy, service_name="compute").data
    print("\nCompute limits (name, scope, value):")
    for v in sorted(values, key=lambda v: v.name):
        if v.name in SHAPES or "gpu" in v.name or "e5" in v.name or "e4" in v.name:
            print(f"  {v.name:32} {v.scope_type:7} {v.availability_domain or '':28} {v.value}")
    print("\nAvailable now (per availability domain):")
    for name in SHAPES:
        for ad in ads:
            try:
                a = limits.get_resource_availability("compute", name, tenancy, availability_domain=ad).data
            except oci.exceptions.ServiceError:
                continue
            if a.available or a.used:
                print(f"  {name:32} {ad:28} available {a.available} used {a.used}")
    compute = oci.core.ComputeClient(config)
    shapes = sorted({s.shape for s in oci.pagination.list_call_get_all_results(
        compute.list_shapes, tenancy).data})
    print("\nShapes offered here:", ", ".join(s for s in shapes if "GPU" in s or "E5" in s or "E4" in s))


if __name__ == "__main__":
    main()
