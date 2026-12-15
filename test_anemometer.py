"""Uji otomatis. Jalankan: python -m unittest discover -s tests -v   (atau: pytest)"""
import os
import sys
import unittest
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import anemometer as an  # noqa: E402


class TestModel(unittest.TestCase):
    def setUp(self):
        self.p = an.Params().resolved()

    def test_faktor_anemometer(self):
        self.assertAlmostEqual(self.p.K, 3.144, places=3)
        self.assertAlmostEqual(self.p.cd2 / self.p.cd1, 0.268, places=3)

    def test_konsistensi_K_dari_kesetimbangan_torsi(self):
        # cd1 (U - R w)^2 = cd2 (U + R w)^2  ->  U / (R w_ss) = K
        U = 5.0
        w = an.omega_ss_nofric(U, self.p)
        self.assertAlmostEqual(U / (self.p.R * w), self.p.K, places=9)
        self.assertAlmostEqual(an.torque_aero(w, U, self.p), 0.0, places=12)

    def test_konstanta_jarak_dan_waktu(self):
        self.assertAlmostEqual(an.distance_constant(self.p), 5.31, places=2)
        self.assertAlmostEqual(an.time_constant(5.0, self.p), 1.06, places=2)

    def test_L_tidak_bergantung_U(self):
        L1 = an.time_constant(2.0, self.p) * 2.0
        L2 = an.time_constant(9.0, self.p) * 9.0
        self.assertAlmostEqual(L1, L2, places=12)

    def test_skala_L_terhadap_I_dan_R(self):
        L0 = an.distance_constant(self.p)
        self.assertAlmostEqual(an.distance_constant(replace(self.p, I=2 * self.p.I)) / L0, 2.0, places=12)
        self.assertAlmostEqual(an.distance_constant(replace(self.p, R=2 * self.p.R)) / L0, 0.25, places=12)

    def test_syarat_awal_analitik(self):
        self.assertEqual(float(an.omega_analytic(0.0, 5.0, self.p)), 0.0)


class TestVerifikasi(unittest.TestCase):
    def setUp(self):
        self.p = an.Params().resolved()

    def test_numerik_vs_analitik(self):
        v = an.verification(self.p)
        self.assertLess(v["galat_relatif"], 1e-8)
        self.assertAlmostEqual(v["K_dari_simulasi"], self.p.K, places=3)

    def test_orde_rk4(self):
        rows = an.convergence_rk4(self.p)
        self.assertAlmostEqual(rows[-1]["orde"], 4.0, delta=0.1)

    def test_konvergensi_rtol_monoton(self):
        e = [r["galat_maks"] for r in an.convergence_rtol(self.p)]
        self.assertTrue(all(a > b for a, b in zip(e, e[1:])))


class TestGesek(unittest.TestCase):
    def setUp(self):
        self.p = an.Params().resolved()
        self.f0 = an.estimate_f0(self.p)

    def test_estimasi_f0_menghasilkan_offset_B(self):
        _, offset = an.calibration_fit(self.p, self.f0)
        self.assertAlmostEqual(offset, self.p.B, places=6)

    def test_tanpa_gesek_offset_nol(self):
        slope, offset = an.calibration_fit(self.p, 0.0)
        self.assertAlmostEqual(offset, 0.0, places=9)
        self.assertAlmostEqual(slope, self.p.A, places=9)

    def test_threshold(self):
        um = an.u_min(self.p, self.f0)
        self.assertEqual(an.omega_ss(0.99 * um, self.p, self.f0), 0.0)
        self.assertGreater(an.omega_ss(1.05 * um, self.p, self.f0), 0.0)

    def test_bias_negatif(self):
        for U in (1.5, 3.0, 5.0, 10.0):
            self.assertLess(an.reading(U, self.p, self.f0) - U, 0.0)

    def test_respons_naik_lebih_cepat_dari_turun(self):
        g = an.exp_gust(self.p, self.f0)
        self.assertGreater(g["rasio"], 2.5)


if __name__ == "__main__":
    unittest.main()
