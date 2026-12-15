import numpy as np
from cobaya.theories.camb.camb import CAMB, CAMBOutputs


class crest_lcdm_theory(CAMB):
    r"""
    CREST Effective UV-Damping Wrapper for CAMB.
    Injects the smooth rational dispersion transfer kernel:
        T(u) = (1 + (pi^2 / 20) * u^2)^(-1/2),  u = k / k_c
    into CAMB's initial primordial scalar power table without hard clipping.
    """

    def get_can_support_params(self):
        return list(super().get_can_support_params()) + ["k_c", "xi_reg"]

    def calculate(self, state, want_derived=True, **params_values_dict):
        # 1. CREST parameters pop (default theory-locked xi_reg = 0.010)
        kc = params_values_dict.pop("k_c", 0.25)
        xi = params_values_dict.pop("xi_reg", 0.010)

        # 2. Transfer calculations
        params, results = self.provider.get_CAMB_transfers()

        # 3. Standard baseline primordial parameters
        args = {
            self.translate_param(p): v
            for p, v in params_values_dict.items()
            if p in self.power_params
        }
        args.update(self.initial_power_args)

        # Primordial values
        ns = params_values_dict.get("ns", args.get("ns", 0.9649))
        if "As" in params_values_dict:
            As = params_values_dict["As"]
        elif "logA" in params_values_dict:
            As = np.exp(params_values_dict["logA"]) * 1e-10
        else:
            As = args.get("As", 2.1e-9)
        pivot = args.get("pivot_scalar", 0.05)

        # 4. Smooth rational dispersion modulation (no clip, IR-matched to pi^2/40)
        ks = np.geomspace(1e-4, 5.0, 3000)
        P_0 = As * (ks / pivot) ** (ns - 1.0)

        u = ks / kc
        T_sq = 1.0 / (1.0 + (np.pi**2 / 20.0) * (u**2))
        P_mod = P_0 * (1.0 - xi * (1.0 - T_sq))

        # Initial power table override via CAMBparams
        results.Params.set_initial_power_table(ks, P_mod)
        results.Params.InitPower.effective_ns_for_nonlinear = ns

        # 5. Non-linear settings
        if self.non_linear_sources or self.non_linear_pk:
            if self.use_non_linear_ratio:
                non_linear_ratio = self.provider.get_non_linear_ratio(results)
                results.Params.NonLinearModel.set_ratio(
                    non_linear_ratio["k_h"],
                    non_linear_ratio["z"],
                    non_linear_ratio["ratio"],
                )
            else:
                nl_args = {
                    self.translate_param(p): v
                    for p, v in params_values_dict.items()
                    if p in self.nonlin_params
                }
                nl_args.update(self.nonlin_args)
                results.Params.NonLinearModel.set_params(**nl_args)

        # 6. Final power spectra solution
        try:
            results.power_spectra_from_transfer()

            if "sigma8" in params_values_dict and hasattr(results.Params.InitPower, "As"):
                sigma8 = results.get_sigma8_0()
                results.Params.InitPower.As *= params_values_dict["sigma8"] ** 2 / sigma8**2
                results.power_spectra_from_transfer()

            # 7. Likelihood collectors
            for product, collector in self.collectors.items():
                if collector:
                    state[product] = collector.method(
                        results, *collector.args, **collector.kwargs
                    )
                    if collector.post:
                        state[product] = collector.post(*state[product])
                else:
                    state[product] = results.copy()
        except self.camb.baseconfig.CAMBError as e:
            if self.stop_at_error:
                self.log.error(
                    "Computation error!\nParameters: %r, %r",
                    dict(state["params"]),
                    dict(self.extra_args),
                )
                raise
            else:
                return False

        # 8. Derived and extra parameters population
        intermediates = CAMBOutputs(
            params, results, results.get_derived_params() if results else None
        )
        if want_derived:
            state["derived"] = self._get_derived_output(intermediates)
        state["derived_extra"] = {
            p: self._get_derived(p, intermediates) for p in self.derived_extra
        }