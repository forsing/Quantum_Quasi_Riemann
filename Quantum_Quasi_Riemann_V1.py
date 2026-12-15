# Quantum_Quasi_Riemann 



# ======================================================================
# Quantum_Quasi_Riemann_V1.py
# ======================================================================
#
# Quantum Quasi Riemann V1
#
# Dirichlet Characters Modulo 41
# Finite Dirichlet Polynomials
# Complex Spectral Transition Learning
# Quantum CRT Fourier Interference
# Coherent Seven-Number Distribution
# Exact Global MAP
#
# Loto 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# ======================================================================
#
# OSNOVNA IDEJA
#
# Multiplikativna grupa modulo 41 ima 40 elemenata.
#
# Svakom broju od 1 do 39 odgovara diskretni logaritam
# u multiplikativnoj grupi modulo 41.
#
# Dirichletovi karakteri predstavljaju kompleksne faze
# multiplikativnih odnosa.
#
# Svako istorijsko kolo kodiram pomocu:
#
# 1. Karaktera proizvoda sedam brojeva.
# 2. Konacnog Dirichletovog polinoma njegovih clanova.
#
# Iz istorijskih prelaza ucim kompleksne zavisnosti
# karaktera izmedju prethodnog i narednog kola.
#
# Dva kvantna registra izvrsavaju koherentnu transformaciju
# naucenog kompleksnog spektra.
#
# Iz Qiskit amplituda dobijam zajednicku raspodelu sedmorke.
#
# Egzaktna normalizacija koristi kombinatoriku modularnih suma.
#
# Dekoder proverava sve sedmorke bez slucajnog uzorkovanja.
#
# ======================================================================


import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import random
import re
import math

from pathlib import Path
from itertools import combinations
from functools import lru_cache
from dataclasses import dataclass

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# CSV FAJLOVI
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

MODULUS = 41
ORDER = MODULUS - 1

REGISTER_QUBITS = 6
REGISTER_SIZE = 1 << REGISTER_QUBITS

TOTAL_QUBITS = 2 * REGISTER_QUBITS
TOTAL_SPACE = 1 << TOTAL_QUBITS

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

TOTAL_COMBINATIONS = math.comb(
    N,
    K
)

MAP_BLOCK_SIZE = 65536

DETAILS = False

EPS = 1.0e-13


# ======================================================================
# PARAMETRI MODELA
#
# sigma:
# realni deo argumenta Dirichletovog polinoma.
#
# tau:
# imaginarni deo argumenta.
#
# interference:
# jacina koherentne kvantne korekcije.
#
# Parametri se biraju hronoloskom validacijom.
# ======================================================================

SPECTRAL_ARGUMENTS = (
    (0.25, 0.75),
    (0.50, 1.50),
    (0.75, 2.50),
)

INTERFERENCE_VALUES = (
    0.08,
    0.30,
    0.75,
)


@dataclass(frozen=True)
class Parameters:

    sigma: float
    tau: float
    interference: float


PARAMETER_GRID = tuple(
    Parameters(
        sigma,
        tau,
        interference
    )
    for sigma, tau in SPECTRAL_ARGUMENTS
    for interference in INTERFERENCE_VALUES
)


# ======================================================================
# STRUKTURE PODATAKA
# ======================================================================

@dataclass
class CombinationGeometry:

    residue_counts: np.ndarray
    single_counts: np.ndarray
    pair_counts: np.ndarray


@dataclass
class JointDistribution:

    quantum_amplitudes: np.ndarray
    coherent_amplitudes: np.ndarray
    partition: float
    residue_mass: np.ndarray


@dataclass
class ModelResult:

    path: Path
    draws: np.ndarray
    parameters: Parameters

    validation: float
    test: float

    next_numbers: tuple
    next_probability: float

    quantum_amplitudes: np.ndarray
    residue_mass: np.ndarray
    product_residue: int


# ======================================================================
# UCITAVANJE CSV FAJLOVA
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl ne postoji: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = re.split(
                r"[,;\s]+",
                line
            )

            if len(fields) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Ocekivano je 7 brojeva."
                )

            try:

                numbers = tuple(
                    int(value)
                    for value in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Neispravna numericka vrednost."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Duplirani brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Broj van intervala 1-39."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int16
    )

    if len(draws) < 100:

        raise ValueError(
            f"{path.name} | Nedovoljno istorijskih kola."
        )

    return draws - 1


# ======================================================================
# PRIMITIVNI KOREN MODULO 41
#
# Multiplikativna grupa nenultih ostataka modulo 41
# ima red 40.
#
# Trazim generator g takav da:
#
# g**0, g**1, ..., g**39
#
# daju svih 40 nenultih ostataka.
# ======================================================================

def find_primitive_root():

    for candidate in range(
        2,
        MODULUS
    ):

        residues = {
            pow(
                candidate,
                exponent,
                MODULUS
            )
            for exponent in range(ORDER)
        }

        if len(residues) == ORDER:

            return candidate

    raise RuntimeError(
        "Nije pronadjen primitivni koren modulo 41."
    )


GENERATOR = find_primitive_root()


# ======================================================================
# DISKRETNI LOGARITMI
#
# Za svaki nenulti ostatak x:
#
# x = g**log_g(x) mod 41
#
# Mnozenje brojeva prelazi u sabiranje diskretnih logaritama.
# ======================================================================

def build_discrete_logs():

    logarithms = np.full(
        MODULUS,
        -1,
        dtype=np.int16
    )

    for exponent in range(ORDER):

        residue = pow(
            GENERATOR,
            exponent,
            MODULUS
        )

        logarithms[residue] = exponent

    if np.any(
        logarithms[1:] < 0
    ):

        raise RuntimeError(
            "Nepotpuna tabela diskretnih logaritama."
        )

    for number in range(
        1,
        MODULUS
    ):

        reconstructed = pow(
            GENERATOR,
            int(logarithms[number]),
            MODULUS
        )

        if reconstructed != number:

            raise RuntimeError(
                "Neispravan diskretni logaritam."
            )

    return logarithms


DISCRETE_LOGS = build_discrete_logs()

NUMBER_LOGS = DISCRETE_LOGS[
    1:N + 1
].copy()

NUMBERS = np.arange(
    1,
    N + 1,
    dtype=np.float64
)

LOG_NUMBERS = np.log(
    NUMBERS
)


# ======================================================================
# DIRICHLETOVI KARAKTERI
#
# chi_k(n) =
#
# exp(2*pi*i*k*log_g(n)/40)
#
# Za k = 0,...,39.
#
# Multiplikativnost:
#
# chi_k(a*b) = chi_k(a) * chi_k(b)
# ======================================================================

CHARACTER_INDICES = np.arange(
    ORDER,
    dtype=np.float64
)

CHARACTER_TABLE = np.exp(
    2j
    * np.pi
    * CHARACTER_INDICES[:, None]
    * CHARACTER_INDICES[None, :]
    / ORDER
)

NUMBER_CHARACTERS = CHARACTER_TABLE[
    :,
    NUMBER_LOGS
]


# ======================================================================
# MODULARNA STRUKTURA KOMBINACIJE
# ======================================================================

def combination_residue(
    numbers,
    number_logs=NUMBER_LOGS
):

    indices = np.asarray(
        numbers,
        dtype=np.intp
    )

    return int(
        number_logs[indices].sum()
        % ORDER
    )


def product_modulo_41(numbers):

    product = 1

    for number in numbers:

        product = (
            product
            * (int(number) + 1)
        ) % MODULUS

    return product


# ======================================================================
# KONACNI DIRICHLETOV POLINOM
#
# Za sedmorku S:
#
# D_b(S,s) =
#
# suma_{n u S} chi_b(n) / n**s
#
# s = sigma + i*tau
#
# Ukljucujem i karakter proizvoda sedmorke:
#
# X_ab(S) =
#
# chi_a(proizvod S) * D_b(S,s)
#
# Dobijam kompleksnu aritmeticku reprezentaciju
# dimenzije 40 x 40.
#
# Ne koristim vrednosti buducih kola.
# ======================================================================

def dirichlet_number_table(
    sigma,
    tau
):

    argument = complex(
        sigma,
        tau
    )

    powers = np.exp(
        -argument * LOG_NUMBERS
    )

    table = (
        NUMBER_CHARACTERS
        * powers[None, :]
    )

    return table


def spectral_observation(
    draw,
    dirichlet_table
):

    residue = combination_residue(
        draw
    )

    product_characters = CHARACTER_TABLE[
        :,
        residue
    ]

    polynomial = dirichlet_table[
        :,
        draw
    ].sum(
        axis=1
    )

    norm = float(
        np.linalg.norm(
            polynomial
        )
    )

    if not np.isfinite(norm) or norm <= EPS:

        raise RuntimeError(
            "Prazan Dirichletov polinom."
        )

    polynomial = (
        polynomial / norm
    )

    observation = (
        product_characters[:, None]
        * polynomial[None, :]
    )

    return observation


# ======================================================================
# UCENJE KOMPLEKSNIH SPEKTRALNIH PRELAZA
#
# Za svaki par karaktera (a,b) ucim kompleksnu
# medjukolsku korelaciju.
#
# X = prethodno kolo
# Y = naredno kolo
#
# C = suma (Y - mean_Y) * conjugate(X - mean_X)
#
# Vx = suma |X - mean_X|**2
# Vy = suma |Y - mean_Y|**2
#
# rho = C / sqrt(Vx * Vy)
#
# Prediktivni spektar:
#
# rho * standardizovana trenutna kompleksna aktivnost.
#
# Ovo je direktno ucenje prenosa pojedinacnih karaktera.
#
# Ne koristi se matrica regresionih tezina izmedju modova.
# ======================================================================

class SpectralHistory:

    def __init__(
        self,
        sigma,
        tau
    ):

        self.sigma = sigma
        self.tau = tau

        self.table = dirichlet_number_table(
            sigma,
            tau
        )

        shape = (
            ORDER,
            ORDER
        )

        self.sum_x = np.zeros(
            shape,
            dtype=np.complex128
        )

        self.sum_y = np.zeros(
            shape,
            dtype=np.complex128
        )

        self.sum_cross = np.zeros(
            shape,
            dtype=np.complex128
        )

        self.sum_abs_x = np.zeros(
            shape,
            dtype=np.float64
        )

        self.sum_abs_y = np.zeros(
            shape,
            dtype=np.float64
        )

        self.current = None

        self.transitions = 0

    def observe(self, draw):

        observation = spectral_observation(
            draw,
            self.table
        )

        if self.current is not None:

            previous = self.current
            following = observation

            self.sum_x += previous
            self.sum_y += following

            self.sum_cross += (
                following
                * previous.conj()
            )

            self.sum_abs_x += (
                previous.real ** 2
                + previous.imag ** 2
            )

            self.sum_abs_y += (
                following.real ** 2
                + following.imag ** 2
            )

            self.transitions += 1

        self.current = observation

    def predict_spectrum(self):

        count = self.transitions

        if count < 2:

            raise RuntimeError(
                "Nedovoljno spektralnih prelaza."
            )

        mean_x = (
            self.sum_x / count
        )

        covariance = (
            self.sum_cross
            - self.sum_y
            * self.sum_x.conj()
            / count
        )

        variance_x = (
            self.sum_abs_x
            - np.abs(self.sum_x) ** 2
            / count
        )

        variance_y = (
            self.sum_abs_y
            - np.abs(self.sum_y) ** 2
            / count
        )

        variance_x = np.maximum(
            variance_x,
            0.0
        )

        variance_y = np.maximum(
            variance_y,
            0.0
        )

        scale = np.sqrt(
            variance_x
            * variance_y
        )

        active = (
            (variance_x > EPS)
            & (variance_y > EPS)
            & (scale > EPS)
        )

        correlation = np.divide(
            covariance,
            scale,
            out=np.zeros_like(
                covariance
            ),
            where=active
        )

        # Kontrola numerickog odstupanja modula korelacije.

        magnitude = np.abs(
            correlation
        )

        correlation /= np.maximum(
            magnitude,
            1.0
        )

        current_deviation = (
            self.current - mean_x
        )

        standard_deviation = np.sqrt(
            variance_x / count
        )

        standardized = np.divide(
            current_deviation,
            standard_deviation,
            out=np.zeros_like(
                current_deviation
            ),
            where=active
        )

        spectrum = (
            correlation
            * standardized
        )

        # Glavni karakter se odvaja od promenljivog spektra.
        #
        # Referentna amplituda se uvodi u zajednickoj
        # raspodeli nakon kvantne transformacije.

        spectrum[0, 0] = 0.0

        norm = float(
            np.linalg.norm(
                spectrum
            )
        )

        if not np.isfinite(norm) or norm <= EPS:

            raise RuntimeError(
                "Degenerisan prediktivni Dirichletov spektar."
            )

        spectrum /= norm

        return spectrum


def build_history(
    draws,
    target_index,
    sigma,
    tau
):

    if not 3 <= target_index <= len(draws):

        raise ValueError(
            "Pogresan indeks spektralne istorije."
        )

    history = SpectralHistory(
        sigma,
        tau
    )

    for index in range(
        target_index
    ):

        history.observe(
            draws[index]
        )

    if history.transitions != target_index - 1:

        raise RuntimeError(
            "Nepotpuna istorija spektralnih prelaza."
        )

    return history


# ======================================================================
# KINESKA TEOREMA O OSTACIMA
#
# 40 = 8 * 5
#
# Svaki indeks k iz Z_40 predstavlja se parom:
#
# k8 = k mod 8
# k5 = k mod 5
#
# Rekonstrukcija:
#
# k = 25*k8 + 16*k5 mod 40
#
# Fourierova faza:
#
# exp(-2*pi*i*k*r/40)
#
# =
#
# exp(-2*pi*i*k8*(5*r)/8)
# *
# exp(-2*pi*i*k5*(2*r)/5)
#
# Svaki registar koristi:
#
# 3 kubita za Z_8
# 3 kubita za Z_5
#
# Pozicije 5,6,7 drugog dela registra nisu aktivne.
# ======================================================================

GROUP_INDICES = np.arange(
    ORDER,
    dtype=np.int32
)

CRT_INPUT = (
    (GROUP_INDICES % 8)
    + 8 * (GROUP_INDICES % 5)
)

CRT_OUTPUT = (
    ((5 * GROUP_INDICES) % 8)
    + 8 * ((2 * GROUP_INDICES) % 5)
)


# ======================================================================
# QISKIT FOURIEROVA TRANSFORMACIJA REDA 8
#
# Negativan znak u kompleksnoj fazi:
#
# exp(-2*pi*i*x*y/8)
#
# Koristim H, kontrolisane faze i SWAP.
# ======================================================================

def append_fourier_8(
    circuit,
    offset
):

    width = 3

    for target in reversed(
        range(width)
    ):

        circuit.h(
            offset + target
        )

        for control in reversed(
            range(target)
        ):

            angle = (
                -np.pi
                / (2 ** (target - control))
            )

            circuit.cp(
                angle,
                offset + control,
                offset + target
            )

    circuit.swap(
        offset,
        offset + 2
    )


# ======================================================================
# QISKIT FOURIEROVA TRANSFORMACIJA REDA 5
#
# Petodimenzionalni unitarni operator ugradjen je
# u registar od tri kubita.
#
# Preostale tri pozicije ostaju nepromenjene.
# ======================================================================

def fourier_5_operator():

    indices = np.arange(
        5,
        dtype=np.float64
    )

    active = np.exp(
        -2j
        * np.pi
        * indices[:, None]
        * indices[None, :]
        / 5.0
    ) / np.sqrt(5.0)

    unitary = np.eye(
        8,
        dtype=np.complex128
    )

    unitary[
        :5,
        :5
    ] = active

    return unitary


# ======================================================================
# QUANTUM CRT FOURIER CIRCUIT
#
# Registar A:
# kubiti 0-5.
#
# Registar B:
# kubiti 6-11.
#
# Kolo izvrsava transformaciju oba aritmeticka registra.
#
# Kompleksno stanje dva registra prenosi medjusobne
# zavisnosti naucenih spektralnih koeficijenata.
# ======================================================================

@lru_cache(maxsize=1)
def build_quantum_circuit():

    circuit = QuantumCircuit(
        TOTAL_QUBITS
    )

    fourier5 = fourier_5_operator()

    for offset in (
        0,
        REGISTER_QUBITS
    ):

        append_fourier_8(
            circuit,
            offset
        )

        circuit.unitary(
            fourier5,
            [
                offset + 3,
                offset + 4,
                offset + 5
            ],
            label="DFT5"
        )

    return circuit


# ======================================================================
# KVANTNA TRANSFORMACIJA NAUCENOG SPEKTRA
#
# Ulazna kompleksna matrica 40 x 40 predstavlja
# amplitudno stanje na dva registra.
#
# Registar B odgovara prvom indeksu matrice.
# Registar A odgovara drugom indeksu matrice.
#
# Qiskit izvrsava obe Fourierove transformacije.
#
# Izlaz:
#
# Psi(r,l) =
#
# 1/40 * suma_a,b
#
# Spectrum(a,b)
# * exp(-2*pi*i*a*r/40)
# * exp(-2*pi*i*b*l/40)
#
# r = diskretni logaritam proizvoda sedmorke
# l = diskretni logaritam pojedinacnog broja
# ======================================================================

def quantum_character_transform(
    spectrum,
    verify=False
):

    if spectrum.shape != (
        ORDER,
        ORDER
    ):

        raise ValueError(
            "Pogresna dimenzija karakter spektra."
        )

    norm = float(
        np.linalg.norm(
            spectrum
        )
    )

    if not np.isfinite(norm) or norm <= EPS:

        raise RuntimeError(
            "Neispravna masa ulaznog spektra."
        )

    normalized = (
        spectrum / norm
    )

    encoded = np.zeros(
        (
            REGISTER_SIZE,
            REGISTER_SIZE
        ),
        dtype=np.complex128
    )

    encoded[
        np.ix_(
            CRT_INPUT,
            CRT_INPUT
        )
    ] = normalized

    initial_state = Statevector(
        encoded.reshape(-1)
    )

    output_state = initial_state.evolve(
        build_quantum_circuit()
    )

    output_matrix = output_state.data.reshape(
        REGISTER_SIZE,
        REGISTER_SIZE
    )

    amplitudes = output_matrix[
        np.ix_(
            CRT_OUTPUT,
            CRT_OUTPUT
        )
    ].copy()

    mass = float(
        np.vdot(
            amplitudes,
            amplitudes
        ).real
    )

    if not np.isclose(
        mass,
        1.0,
        atol=1.0e-10,
        rtol=0.0
    ):

        raise RuntimeError(
            "Quantum CRT transformacija nije sacuvala masu."
        )

    if verify:

        # Nezavisna matematicka kontrola.
        #
        # Referentni izraz ne ucestvuje u predikciji.

        fourier = (
            CHARACTER_TABLE.conj()
            / np.sqrt(ORDER)
        )

        reference = (
            fourier
            @ normalized
            @ fourier.T
        )

        if not np.allclose(
            amplitudes,
            reference,
            atol=1.0e-10,
            rtol=1.0e-9
        ):

            raise RuntimeError(
                "Qiskit CRT i direktna Fourierova "
                "transformacija nisu saglasne."
            )

    return amplitudes


# ======================================================================
# KOMBINATORIKA MODULARNIH SUMA
#
# G(k,r) je broj skupova od k razlicitih brojeva
# ciji zbir diskretnih logaritama daje r modulo 40.
#
# Generisuci polinom:
#
# proizvod_i (1 + z*x**log(i))
#
# Racunam po modulu x**40 - 1.
#
# Ekvivalentno:
#
# x**40 = 1
# ======================================================================

def residue_subset_counts(
    number_logs,
    degree
):

    counts = np.zeros(
        (
            degree + 1,
            ORDER
        ),
        dtype=np.int64
    )

    counts[0, 0] = 1

    for index, value in enumerate(
        number_logs
    ):

        shift = int(
            value
        )

        maximum_degree = min(
            index + 1,
            degree
        )

        for selected in range(
            maximum_degree,
            0,
            -1
        ):

            counts[selected] += np.roll(
                counts[selected - 1],
                shift
            )

    return counts


# ======================================================================
# UKLANJANJE JEDNOG CINIoca GENERISUCEG POLINOMA
#
# Ako je:
#
# G = (1 + z*x**a) * H
#
# tada:
#
# H(k,r) = G(k,r) - H(k-1,r-a)
#
# Dobijam tacne brojeve kombinacija koje ne koriste
# odredjeni pojedinacni broj.
# ======================================================================

def remove_residue_factor(
    counts,
    shift
):

    result = np.zeros_like(
        counts
    )

    result[0] = counts[0]

    for degree in range(
        1,
        len(counts)
    ):

        result[degree] = (
            counts[degree]
            - np.roll(
                result[degree - 1],
                int(shift)
            )
        )

    if np.any(result < 0):

        raise RuntimeError(
            "Negativan koeficijent modularnog polinoma."
        )

    return result


# ======================================================================
# EGZAKTNA KOMBINATORNA GEOMETRIJA
#
# C(r):
# broj sedmorki ukupnog ostatka r.
#
# C(r,i):
# broj sedmorki ostatka r koje sadrze broj i.
#
# C(r,i,j):
# broj sedmorki ostatka r koje sadrze oba broja i i j.
#
# Ove vrednosti zavise samo od Loto 7/39 prostora.
#
# Ne sadrze istorijske podatke.
# ======================================================================

def build_combination_geometry(
    number_logs
):

    n = len(number_logs)

    all_counts = residue_subset_counts(
        number_logs,
        K
    )

    residue_counts = all_counts[K].copy()

    single_counts = np.zeros(
        (ORDER, n),
        dtype=np.int64
    )

    pair_counts = np.zeros(
        (ORDER, n, n),
        dtype=np.int64
    )

    for first in range(n):

        first_log = int(
            number_logs[first]
        )

        without_first = remove_residue_factor(
            all_counts,
            first_log
        )

        single_counts[:, first] = np.roll(
            without_first[K - 1],
            first_log
        )

        pair_counts[
            :,
            first,
            first
        ] = single_counts[:, first]

        for second in range(
            first + 1,
            n
        ):

            second_log = int(
                number_logs[second]
            )

            without_both = remove_residue_factor(
                without_first,
                second_log
            )

            values = np.roll(
                without_both[K - 2],
                (first_log + second_log) % ORDER
            )

            pair_counts[
                :,
                first,
                second
            ] = values

            pair_counts[
                :,
                second,
                first
            ] = values

    expected = math.comb(
        n,
        K
    )

    if int(
        residue_counts.sum()
    ) != expected:

        raise RuntimeError(
            "Nepotpuna modularna kombinatorika."
        )

    if not np.array_equal(
        single_counts.sum(axis=1),
        K * residue_counts
    ):

        raise RuntimeError(
            "Pogresna modularna zastupljenost brojeva."
        )

    if not np.array_equal(
        pair_counts.sum(axis=2),
        K * single_counts
    ):

        raise RuntimeError(
            "Pogresna modularna zastupljenost parova."
        )

    return CombinationGeometry(
        residue_counts=residue_counts,
        single_counts=single_counts,
        pair_counts=pair_counts.astype(
            np.float64
        )
    )


# ======================================================================
# KOHERENTNE AMPLITUDE POJEDINACNIH BROJEVA
#
# Psi(r,l) je kompleksna Qiskit amplituda.
#
# B(r,i) =
#
# 1 + lambda * Psi(r,log(i)) / max|Psi|
#
# Referentna amplituda omogucava interferenciju
# sa naucenim kompleksnim signalom.
#
# lambda je manja od 1.
#
# Zato svaka dozvoljena sedmorka zadrzava pozitivnu masu.
# ======================================================================

def coherent_number_amplitudes(
    quantum_amplitudes,
    interference,
    number_logs=NUMBER_LOGS
):

    if not 0.0 < interference < 1.0:

        raise ValueError(
            "Interferencija mora biti u intervalu (0,1)."
        )

    selected = quantum_amplitudes[
        :,
        number_logs
    ]

    scale = float(
        np.max(
            np.abs(selected)
        )
    )

    if not np.isfinite(scale) or scale <= EPS:

        raise RuntimeError(
            "Nema aktivnih kvantnih karaktera."
        )

    coherent = (
        1.0
        + interference
        * selected
        / scale
    )

    return coherent


# ======================================================================
# ZAJEDNICKA RASPODELA SEDAM BROJEVA
#
# Za skup S:
#
# r(S) = suma diskretnih logaritama modulo 40.
#
# A(S) = suma_{i u S} B(r(S),i)
#
# score(S) = |A(S)|**2
#
# P(S) = score(S) / Z
#
# Egzaktna normalizacija:
#
# Z =
#
# suma_r suma_i,j
#
# C(r,i,j)
# * B(r,i)
# * conjugate(B(r,j))
#
# Kompleksne amplitude se sabiraju pre izracunavanja
# kvadrata modula.
#
# Time se cuvaju interferentni clanovi izmedju brojeva.
# ======================================================================

def build_distribution(
    geometry,
    quantum_amplitudes,
    interference,
    number_logs=NUMBER_LOGS
):

    coherent = coherent_number_amplitudes(
        quantum_amplitudes,
        interference,
        number_logs
    )

    residue_scores_complex = np.einsum(
        "ri,rij,rj->r",
        coherent,
        geometry.pair_counts,
        coherent.conj(),
        optimize=False
    )

    imaginary_error = float(
        np.max(
            np.abs(
                residue_scores_complex.imag
            )
        )
    )

    real_scale = max(
        1.0,
        float(
            np.max(
                np.abs(
                    residue_scores_complex.real
                )
            )
        )
    )

    if imaginary_error > 1.0e-10 * real_scale:

        raise RuntimeError(
            "Neocekivana imaginarna masa raspodele."
        )

    residue_scores = (
        residue_scores_complex.real.copy()
    )

    if np.any(
        residue_scores < -1.0e-8
    ):

        raise RuntimeError(
            "Negativna masa modularne klase."
        )

    residue_scores = np.maximum(
        residue_scores,
        0.0
    )

    partition = float(
        residue_scores.sum()
    )

    if not np.isfinite(partition) or partition <= 0.0:

        raise RuntimeError(
            "Neispravna Dirichletova normalizacija."
        )

    residue_mass = (
        residue_scores / partition
    )

    if not np.isclose(
        residue_mass.sum(),
        1.0,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Raspodela modularnih klasa nije normalizovana."
        )

    return JointDistribution(
        quantum_amplitudes=quantum_amplitudes,
        coherent_amplitudes=coherent,
        partition=partition,
        residue_mass=residue_mass
    )


# ======================================================================
# VEROVATNOCA JEDNE SEDMORKE
# ======================================================================

def joint_probability(
    distribution,
    numbers,
    number_logs=NUMBER_LOGS
):

    indices = np.asarray(
        numbers,
        dtype=np.intp
    )

    if len(indices) != K:

        raise ValueError(
            "Potrebno je sedam brojeva."
        )

    if len(np.unique(indices)) != K:

        raise ValueError(
            "Sedmorka sadrzi duplikate."
        )

    residue = combination_residue(
        indices,
        number_logs
    )

    amplitude = (
        distribution.coherent_amplitudes[
            residue,
            indices
        ].sum()
    )

    probability = float(
        (
            amplitude.real ** 2
            + amplitude.imag ** 2
        )
        / distribution.partition
    )

    if not np.isfinite(probability):

        raise RuntimeError(
            "Neispravna verovatnoca sedmorke."
        )

    if probability <= 0.0 or probability > 1.0 + 1.0e-10:

        raise RuntimeError(
            "Verovatnoca sedmorke van dozvoljenog intervala."
        )

    return probability


def combination_nll(
    distribution,
    actual_draw
):

    probability = joint_probability(
        distribution,
        actual_draw
    )

    return -math.log(
        probability
    )


# ======================================================================
# HRONOLOSKA VALIDACIJA
#
# Za svaki spektralni argument odrzavam sopstvenu
# kompleksnu istoriju.
#
# Svako validaciono kolo prvo se predvidja.
#
# Tek nakon merenja NLL rezultat postaje deo istorije.
#
# Test ne ucestvuje u izboru parametara.
# ======================================================================

def select_parameters(
    draws,
    geometry,
    validation_start,
    validation_end
):

    histories = {

        (sigma, tau): build_history(
            draws,
            validation_start,
            sigma,
            tau
        )

        for sigma, tau in SPECTRAL_ARGUMENTS
    }

    losses = {

        parameters: 0.0

        for parameters in PARAMETER_GRID
    }

    prediction_count = 0

    for target in range(
        validation_start,
        validation_end
    ):

        actual = draws[target]

        for sigma, tau in SPECTRAL_ARGUMENTS:

            history = histories[
                (sigma, tau)
            ]

            spectrum = history.predict_spectrum()

            amplitudes = quantum_character_transform(
                spectrum
            )

            for interference in INTERFERENCE_VALUES:

                parameters = Parameters(
                    sigma,
                    tau,
                    interference
                )

                distribution = build_distribution(
                    geometry,
                    amplitudes,
                    interference
                )

                losses[parameters] += combination_nll(
                    distribution,
                    actual
                )

            history.observe(
                actual
            )

        prediction_count += 1

    if prediction_count == 0:

        raise RuntimeError(
            "Prazan validacioni skup."
        )

    mean_losses = {

        parameters: loss / prediction_count

        for parameters, loss in losses.items()
    }

    best_parameters = min(
        mean_losses,
        key=mean_losses.get
    )

    best_loss = float(
        mean_losses[best_parameters]
    )

    if not np.isfinite(best_loss):

        raise RuntimeError(
            "Nijedan validacioni model nema konacan NLL."
        )

    return best_parameters, best_loss


# ======================================================================
# NEZAVISNI HRONOLOSKI TEST
#
# Parametri su zamrznuti nakon validacije.
#
# Istorija se azurira tek nakon predikcije svakog kola.
# ======================================================================

def evaluate_test(
    draws,
    geometry,
    test_start,
    parameters
):

    history = build_history(
        draws,
        test_start,
        parameters.sigma,
        parameters.tau
    )

    total_loss = 0.0
    prediction_count = 0

    for target in range(
        test_start,
        len(draws)
    ):

        spectrum = history.predict_spectrum()

        amplitudes = quantum_character_transform(
            spectrum
        )

        distribution = build_distribution(
            geometry,
            amplitudes,
            parameters.interference
        )

        total_loss += combination_nll(
            distribution,
            draws[target]
        )

        history.observe(
            draws[target]
        )

        prediction_count += 1

    if prediction_count == 0:

        raise RuntimeError(
            "Prazan test skup."
        )

    return total_loss / prediction_count


# ======================================================================
# PROVERA NEXT KOMBINACIJE
# ======================================================================

def valid_next_numbers(
    numbers,
    n=N
):

    values = tuple(
        sorted(
            int(value)
            for value in numbers
        )
    )

    if len(values) != K:

        return False

    if len(set(values)) != K:

        return False

    if min(values) < 0 or max(values) >= n:

        return False

    for index in range(3):

        if values[index + 4] - values[index] == 4:

            return False

    return True


# ======================================================================
# EXACT GLOBAL MAP
#
# SVAKA SEDMORKA IMA JEDINSTVENU DEKOMPOZICIJU
#
# a < b < c < pivot < d < e < f
#
# Leva trojka:
#
# a, b, c
#
# Centralni broj:
#
# pivot
#
# Desna trojka:
#
# d, e, f
#
# Racunam modularne ostatke obe trojke.
#
# Zatim za svaki moguci ukupni ostatak sabiram
# odgovarajuce kompleksne amplitude.
#
# Time se obradjuju sve sedmorke bez cuvanja
# 15.380.937 kombinacija u memoriji.
#
# Zbir svih skorova nezavisno proverava analiticki
# izracunatu partition funkciju.
# ======================================================================

@lru_cache(maxsize=4)
def all_triples(n):

    triples = np.asarray(
        list(
            combinations(
                range(n),
                3
            )
        ),
        dtype=np.int16
    )

    triples.setflags(
        write=False
    )

    return triples


def exact_global_map(
    distribution,
    number_logs=NUMBER_LOGS
):

    n = len(number_logs)

    if n < K:

        raise ValueError(
            "Nedovoljno brojeva za sedmorku."
        )

    triples = all_triples(
        n
    )

    coherent = distribution.coherent_amplitudes

    expected_count = math.comb(
        n,
        K
    )

    evaluated = 0
    accumulated_score = 0.0

    best_score = -1.0
    best_combination = None

    raw_best_score = -1.0
    raw_best_combination = None

    for pivot in range(
        3,
        n - 3
    ):

        left = triples[
            triples[:, 2] < pivot
        ]

        right = triples[
            triples[:, 0] > pivot
        ]

        if len(left) == 0 or len(right) == 0:
            continue

        left_residues = (
            number_logs[left].sum(
                axis=1,
                dtype=np.int32
            )
            % ORDER
        )

        right_residues = (
            number_logs[right].sum(
                axis=1,
                dtype=np.int32
            )
            % ORDER
        )

        pivot_log = int(
            number_logs[pivot]
        )

        # ----------------------------------------------------------
        # Amplitude svih trojki za svih 40 modularnih ostataka.
        #
        # Dimenzije:
        #
        # broj_trojki x 40
        # ----------------------------------------------------------

        left_amplitudes = (
            coherent[:, left[:, 0]]
            + coherent[:, left[:, 1]]
            + coherent[:, left[:, 2]]
        ).T.copy()

        right_amplitudes = (
            coherent[:, right[:, 0]]
            + coherent[:, right[:, 1]]
            + coherent[:, right[:, 2]]
        ).T.copy()

        # ----------------------------------------------------------
        # Uzastopni niz neposredno levo od centralnog broja.
        # ----------------------------------------------------------

        left_run = (
            (left[:, 2] == pivot - 1).astype(np.int16)
            +
            (
                (left[:, 2] == pivot - 1)
                & (left[:, 1] == pivot - 2)
            ).astype(np.int16)
            +
            (
                (left[:, 2] == pivot - 1)
                & (left[:, 1] == pivot - 2)
                & (left[:, 0] == pivot - 3)
            ).astype(np.int16)
        )

        # ----------------------------------------------------------
        # Uzastopni niz neposredno desno od centralnog broja.
        # ----------------------------------------------------------

        right_run = (
            (right[:, 0] == pivot + 1).astype(np.int16)
            +
            (
                (right[:, 0] == pivot + 1)
                & (right[:, 1] == pivot + 2)
            ).astype(np.int16)
            +
            (
                (right[:, 0] == pivot + 1)
                & (right[:, 1] == pivot + 2)
                & (right[:, 2] == pivot + 3)
            ).astype(np.int16)
        )

        right_count = len(right)

        pair_count = (
            len(left)
            * right_count
        )

        for start in range(
            0,
            pair_count,
            MAP_BLOCK_SIZE
        ):

            stop = min(
                start + MAP_BLOCK_SIZE,
                pair_count
            )

            positions = np.arange(
                start,
                stop,
                dtype=np.int64
            )

            left_index = (
                positions // right_count
            )

            right_index = (
                positions % right_count
            )

            residues = (
                left_residues[left_index]
                + pivot_log
                + right_residues[right_index]
            ) % ORDER

            # ------------------------------------------------------
            # Koherentna amplituda svih sedam brojeva.
            # ------------------------------------------------------

            amplitudes = (
                left_amplitudes[
                    left_index,
                    residues
                ]
                + coherent[
                    residues,
                    pivot
                ]
                + right_amplitudes[
                    right_index,
                    residues
                ]
            )

            scores = (
                amplitudes.real ** 2
                + amplitudes.imag ** 2
            )

            if not np.all(
                np.isfinite(scores)
            ):

                raise RuntimeError(
                    "Neispravni kompleksni MAP skorovi."
                )

            accumulated_score += float(
                scores.sum(
                    dtype=np.float64
                )
            )

            evaluated += len(scores)

            # ------------------------------------------------------
            # Maksimum bez NEXT ogranicenja.
            # ------------------------------------------------------

            raw_index = int(
                np.argmax(scores)
            )

            raw_score = float(
                scores[raw_index]
            )

            if raw_score > raw_best_score:

                raw_best_score = raw_score

                raw_best_combination = (
                    tuple(
                        int(value)
                        for value in left[
                            left_index[raw_index]
                        ]
                    )
                    + (pivot,)
                    + tuple(
                        int(value)
                        for value in right[
                            right_index[raw_index]
                        ]
                    )
                )

            # ------------------------------------------------------
            # Svaki niz od najmanje pet uzastopnih brojeva
            # mora ukljucivati centralni broj.
            #
            # Sa svake strane centralnog broja postoje
            # najvise tri izabrana elementa.
            # ------------------------------------------------------

            valid = (
                left_run[left_index]
                + 1
                + right_run[right_index]
                <= 4
            )

            if valid[raw_index]:

                candidate_index = raw_index

            else:

                if not np.any(valid):
                    continue

                masked_scores = np.where(
                    valid,
                    scores,
                    -1.0
                )

                candidate_index = int(
                    np.argmax(
                        masked_scores
                    )
                )

            candidate_score = float(
                scores[candidate_index]
            )

            if candidate_score > best_score:

                best_score = candidate_score

                best_combination = (
                    tuple(
                        int(value)
                        for value in left[
                            left_index[candidate_index]
                        ]
                    )
                    + (pivot,)
                    + tuple(
                        int(value)
                        for value in right[
                            right_index[candidate_index]
                        ]
                    )
                )

    # --------------------------------------------------------------
    # Potpunost pretrage.
    # --------------------------------------------------------------

    if evaluated != expected_count:

        raise RuntimeError(
            f"Nepotpuna MAP pretraga: "
            f"{evaluated} umesto {expected_count}."
        )

    # --------------------------------------------------------------
    # Nezavisna provera ukupne verovatnoce.
    # --------------------------------------------------------------

    total_mass = (
        accumulated_score
        / distribution.partition
    )

    if not np.isclose(
        total_mass,
        1.0,
        atol=1.0e-9,
        rtol=1.0e-9
    ):

        raise RuntimeError(
            f"Neispravna ukupna masa: "
            f"{total_mass:.14f}."
        )

    if best_combination is None:

        raise RuntimeError(
            "Nije pronadjena dozvoljena NEXT kombinacija."
        )

    if not valid_next_numbers(
        best_combination,
        n=n
    ):

        raise RuntimeError(
            "MAP kombinacija krsi NEXT pravila."
        )

    if best_score <= 0.0:

        raise RuntimeError(
            "Nulta masa najboljeg rezultata."
        )

    best_probability = (
        best_score
        / distribution.partition
    )

    raw_probability = (
        raw_best_score
        / distribution.partition
    )

    direct_probability = joint_probability(
        distribution,
        best_combination,
        number_logs=number_logs
    )

    if not np.isclose(
        direct_probability,
        best_probability,
        atol=1.0e-20,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Direktna i optimizovana MAP verovatnoca "
            "nisu saglasne."
        )

    if best_probability > (
        raw_probability
        * (1.0 + 1.0e-10)
    ):

        raise RuntimeError(
            "Ograniceni maksimum je veci "
            "od globalnog maksimuma."
        )

    return (
        best_combination,
        best_probability,
        total_mass,
        raw_best_combination,
        raw_probability
    )


# ======================================================================
# PROVERA DIRICHLETOVIH KARAKTERA
# ======================================================================

def verify_characters():

    if len(
        np.unique(NUMBER_LOGS)
    ) != N:

        raise RuntimeError(
            "Diskretni logaritmi nisu jedinstveni."
        )

    identity = (
        CHARACTER_TABLE
        @ CHARACTER_TABLE.conj().T
        / ORDER
    )

    if not np.allclose(
        identity,
        np.eye(ORDER),
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Dirichletovi karakteri nisu ortogonalni."
        )

    for first in range(
        1,
        MODULUS
    ):

        for second in range(
            1,
            MODULUS
        ):

            product = (
                first * second
            ) % MODULUS

            left = CHARACTER_TABLE[
                :,
                DISCRETE_LOGS[product]
            ]

            right = (
                CHARACTER_TABLE[
                    :,
                    DISCRETE_LOGS[first]
                ]
                * CHARACTER_TABLE[
                    :,
                    DISCRETE_LOGS[second]
                ]
            )

            if not np.allclose(
                left,
                right,
                atol=1.0e-10,
                rtol=1.0e-10
            ):

                raise RuntimeError(
                    "Narusena multiplikativnost karaktera."
                )


# ======================================================================
# PROVERA QUANTUM CRT TRANSFORMACIJE
#
# Deterministicki kompleksni ulaz.
#
# Nema slucajnog uzorkovanja.
# ======================================================================

def verify_quantum_transform():

    if len(
        np.unique(CRT_INPUT)
    ) != ORDER:

        raise RuntimeError(
            "Neispravno CRT kodiranje."
        )

    if len(
        np.unique(CRT_OUTPUT)
    ) != ORDER:

        raise RuntimeError(
            "Neispravno CRT dekodiranje."
        )

    a, b = np.indices(
        (ORDER, ORDER)
    )

    spectrum = (
        np.cos(
            (a + 1) * (b + 2) / 17.0
        )
        + 1j
        * np.sin(
            (a + 3) * (b + 1) / 11.0
        )
    )

    spectrum[0, 0] = 0.0

    spectrum /= np.linalg.norm(
        spectrum
    )

    amplitudes = quantum_character_transform(
        spectrum,
        verify=True
    )

    if not np.isclose(
        np.linalg.norm(
            amplitudes
        ),
        1.0,
        atol=1.0e-10
    ):

        raise RuntimeError(
            "Neispravna norma Quantum CRT izlaza."
        )

    # --------------------------------------------------------------
    # Izolovani karakter.
    # --------------------------------------------------------------

    isolated = np.zeros(
        (ORDER, ORDER),
        dtype=np.complex128
    )

    isolated[7, 19] = 1.0

    isolated_output = quantum_character_transform(
        isolated,
        verify=True
    )

    expected_modulus = (
        1.0 / ORDER
    )

    if not np.allclose(
        np.abs(isolated_output),
        expected_modulus,
        atol=1.0e-11,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Neispravna transformacija izolovanog karaktera."
        )


# ======================================================================
# NEZAVISNA PROVERA ZAJEDNICKE RASPODELE
#
# Mali deterministicki prostor 1-12.
#
# Direktno proveravam sve sedmorke i poredimo:
#
# - modularne klase
# - pojedinacne zastupljenosti
# - zastupljenosti parova
# - normalizaciju
# - dozvoljeni globalni MAP
# ======================================================================

def verify_exact_model():

    n = 12

    number_logs = NUMBER_LOGS[
        :n
    ].copy()

    geometry = build_combination_geometry(
        number_logs
    )

    a, b = np.indices(
        (ORDER, ORDER)
    )

    spectrum = (
        np.cos(
            (a + 1) * (b + 2) / 9.0
        )
        + 1j
        * np.sin(
            (a + 2) * (b + 3) / 13.0
        )
    )

    spectrum[0, 0] = 0.0

    amplitudes = quantum_character_transform(
        spectrum,
        verify=True
    )

    distribution = build_distribution(
        geometry,
        amplitudes,
        0.55,
        number_logs=number_logs
    )

    direct_counts = np.zeros(
        ORDER,
        dtype=np.int64
    )

    direct_single = np.zeros(
        (ORDER, n),
        dtype=np.int64
    )

    direct_pairs = np.zeros(
        (ORDER, n, n),
        dtype=np.int64
    )

    direct_mass = 0.0
    direct_maximum = -1.0

    for subset in combinations(
        range(n),
        K
    ):

        indices = np.asarray(
            subset,
            dtype=np.intp
        )

        residue = combination_residue(
            indices,
            number_logs
        )

        direct_counts[residue] += 1

        direct_single[
            residue,
            indices
        ] += 1

        direct_pairs[residue][
            np.ix_(
                indices,
                indices
            )
        ] += 1

        probability = joint_probability(
            distribution,
            subset,
            number_logs=number_logs
        )

        direct_mass += probability

        if valid_next_numbers(
            subset,
            n=n
        ):

            direct_maximum = max(
                direct_maximum,
                probability
            )

    if not np.array_equal(
        direct_counts,
        geometry.residue_counts
    ):

        raise RuntimeError(
            "Neispravna modularna kombinatorika."
        )

    if not np.array_equal(
        direct_single,
        geometry.single_counts
    ):

        raise RuntimeError(
            "Neispravna zastupljenost pojedinacnih brojeva."
        )

    if not np.array_equal(
        direct_pairs,
        geometry.pair_counts
    ):

        raise RuntimeError(
            "Neispravna zastupljenost parova."
        )

    if not np.isclose(
        direct_mass,
        1.0,
        atol=1.0e-10,
        rtol=0.0
    ):

        raise RuntimeError(
            "Kontrolna raspodela nije normalizovana."
        )

    (
        _,
        optimized_probability,
        optimized_mass,
        _,
        _
    ) = exact_global_map(
        distribution,
        number_logs=number_logs
    )

    if not np.isclose(
        optimized_mass,
        direct_mass,
        atol=1.0e-10,
        rtol=0.0
    ):

        raise RuntimeError(
            "Neispravna normalizacija MAP dekodera."
        )

    if not np.isclose(
        optimized_probability,
        direct_maximum,
        atol=1.0e-13,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "MAP dekoder nije pronasao globalni maksimum."
        )


# ======================================================================
# FORMATIRANJE
# ======================================================================

def format_numbers(numbers):

    return " ".join(
        f"{int(number):02d}"
        for number in numbers
    )


# ======================================================================
# JEDAN NEZAVISAN MODEL ZA JEDAN CSV
# ======================================================================

def run_model(
    path,
    geometry
):

    draws = load_csv(
        path
    )

    n = len(draws)

    validation_start = int(
        n * TRAIN_RATIO
    )

    test_start = int(
        n * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    if not (
        3 <= validation_start
        < test_start
        < n
    ):

        raise RuntimeError(
            "Neispravna hronoloska podela."
        )

    # --------------------------------------------------------------
    # VALIDACIJA
    # --------------------------------------------------------------

    parameters, validation_loss = select_parameters(
        draws,
        geometry,
        validation_start,
        test_start
    )

    # --------------------------------------------------------------
    # TEST
    # --------------------------------------------------------------

    test_loss = evaluate_test(
        draws,
        geometry,
        test_start,
        parameters
    )

    # --------------------------------------------------------------
    # ZAVRSNO UCENJE NA CELOJ ISTORIJI
    # --------------------------------------------------------------

    final_history = build_history(
        draws,
        n,
        parameters.sigma,
        parameters.tau
    )

    if final_history.transitions != n - 1:

        raise RuntimeError(
            "Zavrsni model nije koristio celu istoriju."
        )

    # --------------------------------------------------------------
    # QUANTUM NEXT
    # --------------------------------------------------------------

    final_spectrum = (
        final_history.predict_spectrum()
    )

    quantum_amplitudes = quantum_character_transform(
        final_spectrum,
        verify=True
    )

    distribution = build_distribution(
        geometry,
        quantum_amplitudes,
        parameters.interference
    )

    # --------------------------------------------------------------
    # PROVERA DEGENERACIJE KVANTNE RASPODELE
    # --------------------------------------------------------------

    amplitude_variation = float(
        np.max(
            np.abs(
                distribution.coherent_amplitudes
                - distribution.coherent_amplitudes.mean()
            )
        )
    )

    if amplitude_variation <= EPS:

        raise RuntimeError(
            "Degenerisana kompleksna prediktivna raspodela."
        )

    # --------------------------------------------------------------
    # EXACT GLOBAL MAP
    # --------------------------------------------------------------

    (
        best_combination,
        best_probability,
        total_mass,
        raw_combination,
        raw_probability
    ) = exact_global_map(
        distribution
    )

    next_numbers = tuple(
        int(number) + 1
        for number in best_combination
    )

    # --------------------------------------------------------------
    # PROVERA MULTIPLIKATIVNE STRUKTURE NEXT REZULTATA
    # --------------------------------------------------------------

    residue = combination_residue(
        best_combination
    )

    direct_product = product_modulo_41(
        best_combination
    )

    reconstructed_product = pow(
        GENERATOR,
        residue,
        MODULUS
    )

    if direct_product != reconstructed_product:

        raise RuntimeError(
            "Proizvod NEXT brojeva nije saglasan "
            "sa diskretnim logaritmima."
        )

    # --------------------------------------------------------------
    # KRATAK ISPIS
    # --------------------------------------------------------------

    print(path.name)

    print(
        f"VALIDACIJA | NLL {validation_loss:.8f}"
    )

    print(
        f"TEST       | NLL {test_loss:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(next_numbers)}"
    )

    # --------------------------------------------------------------
    # OPCIONA DIJAGNOSTIKA
    # --------------------------------------------------------------

    if DETAILS:

        print(
            f"KOLA       | {n}"
        )

        print(
            f"PRELAZI    | {final_history.transitions}"
        )

        print(
            f"GENERATOR  | {GENERATOR}"
        )

        print(
            f"SIGMA      | {parameters.sigma:.6f}"
        )

        print(
            f"TAU        | {parameters.tau:.6f}"
        )

        print(
            f"Q INTERF   | {parameters.interference:.6f}"
        )

        print(
            f"LOG MOD 40 | {residue}"
        )

        print(
            f"PROD MOD41 | {direct_product}"
        )

        print(
            f"KLASA      | "
            f"{int(geometry.residue_counts[residue])}"
        )

        print(
            f"PARTITION  | {distribution.partition:.12e}"
        )

        print(
            f"MASA       | {total_mass:.12f}"
        )

        print(
            f"P(NEXT)    | {best_probability:.14e}"
        )

        print(
            f"KOMBINACIJE| {TOTAL_COMBINATIONS}"
        )

        if raw_combination != best_combination:

            raw_numbers = tuple(
                int(value) + 1
                for value in raw_combination
            )

            print(
                f"RAW MAP    | {format_numbers(raw_numbers)}"
            )

            print(
                f"RAW P      | {raw_probability:.14e}"
            )

    print()

    return ModelResult(
        path=path,
        draws=draws,
        parameters=parameters,
        validation=validation_loss,
        test=test_loss,
        next_numbers=next_numbers,
        next_probability=best_probability,
        quantum_amplitudes=(
            quantum_amplitudes.copy()
        ),
        residue_mass=(
            distribution.residue_mass.copy()
        ),
        product_residue=direct_product
    )


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
#
# Proveravam:
#
# - istorijske ulaze
# - kompleksne kvantne amplitude
# - naucene spektralne parametre
# - verovatnoce modularnih klasa
#
# Ne menjam jednake rezultate proizvoljno.
# ======================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.draws,
            second.draws
        )

        same_parameters = (
            first.parameters
            == second.parameters
        )

        same_amplitudes = np.allclose(
            first.quantum_amplitudes,
            second.quantum_amplitudes,
            atol=1.0e-12,
            rtol=1.0e-10
        )

        same_mass = np.allclose(
            first.residue_mass,
            second.residue_mass,
            atol=1.0e-13,
            rtol=1.0e-10
        )

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(first.path.name)
        print(second.path.name)

        if same_history:

            print(
                "Ulazne istorije su identicne."
            )

        elif (
            same_parameters
            and same_amplitudes
            and same_mass
        ):

            print(
                "UPOZORENJE | Razlicite istorije daju "
                "istu kompleksnu prediktivnu strukturu."
            )

        elif same_amplitudes:

            print(
                "Iste kvantne amplitude uz razlicite "
                "parametre prediktivne raspodele."
            )

        else:

            print(
                "Razlicite kompleksne aritmeticke amplitude "
                "imaju isti dozvoljeni MAP maksimum."
            )

        if DETAILS:

            amplitude_distance = float(
                np.linalg.norm(
                    first.quantum_amplitudes
                    - second.quantum_amplitudes
                )
            )

            structural_distance = 0.5 * float(
                np.abs(
                    first.residue_mass
                    - second.residue_mass
                ).sum()
            )

            print(
                f"Q DISTANCE | {amplitude_distance:.12f}"
            )

            print(
                f"TV MODULAR | {structural_distance:.12f}"
            )

            print(
                f"P1         | {first.next_probability:.14e}"
            )

            print(
                f"P2         | {second.next_probability:.14e}"
            )

        print()


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 66)
    print("Quantum Quasi Riemann V1")
    print("Dirichlet Characters | Complex Spectral Transitions")
    print("Qiskit 12 Qubits | CRT Fourier | Exact Coherent MAP")
    print("=" * 66)
    print()

    # --------------------------------------------------------------
    # Deterministicke interne matematicke provere.
    # --------------------------------------------------------------

    verify_characters()

    verify_quantum_transform()

    verify_exact_model()

    # --------------------------------------------------------------
    # Zajednicka kombinatorna geometrija Loto 7/39.
    #
    # Ne sadrzi istorijske rezultate.
    #
    # Svaki CSV dobija zasebno spektralno ucenje.
    # --------------------------------------------------------------

    geometry = build_combination_geometry(
        NUMBER_LOGS
    )

    if int(
        geometry.residue_counts.sum()
    ) != TOTAL_COMBINATIONS:

        raise RuntimeError(
            "Nepotpuna kombinatorika Loto 7/39."
        )

    if DETAILS:

        print(
            f"MODULUS          | {MODULUS}"
        )

        print(
            f"GENERATOR        | {GENERATOR}"
        )

        print(
            f"KARAKTERI        | {ORDER}"
        )

        print(
            f"AKTIVNA STANJA   | {ORDER * ORDER}"
        )

        print(
            f"KVANTNA STANJA   | {TOTAL_SPACE}"
        )

        print(
            f"UKUPNO SEDMORKI  | {TOTAL_COMBINATIONS}"
        )

        print()

    results = []

    for path in FILES:

        result = run_model(
            path,
            geometry
        )

        results.append(result)

    check_duplicate_results(
        results
    )

    print("=" * 66)


# ======================================================================
# POKRETANJE
# ======================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Quasi Riemann V1
Dirichlet Characters | Complex Spectral Transitions
Qiskit 12 Qubits | CRT Fourier | Exact Coherent MAP
==================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.54862486
TEST       | NLL 16.54880896
NEXT       | 01 06 08 22 28 37 38

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.54836874
TEST       | NLL 16.54915304
NEXT       | 09 13 22 30 31 36 37

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.54672305
TEST       | NLL 16.54888742
NEXT       | 04 19 21 23 30 36 38

==================================================================
"""



"""
Dirichletovi karakteri i L-funkcije.


- Koristim multiplikativne karaktere modulo 41.
- Učim promene kompleksnih aritmetičkih obrazaca između uzastopnih kola.
- Qiskit simulira konstruktivnu i destruktivnu interferenciju karaktera.
- NEXT određujem iz zajedničke raspodele sedmorki.

Modularne simetrije i kompleksne faze.

Qiskit amplitude utiču na izbor cele sedmorke, uključujući kombinacije sa istim proizvodom modulo 41.


- Dirichletovi karakteri: multiplikativna grupa modulo 41.
- Kompleksna analiza: konačni Dirichletovi polinomi i učenje promena kompleksnih koeficijenata.
- Quantum: 12 kubita, dva registra i kvantna Fourierova transformacija preko dekompozicije \(40=8\times5\).
- Raspodela: koherentno sabiranje kompleksnih amplituda sedam brojeva.
- NEXT: egzaktna pretraga svih 15.380.937 kombinacija.
- Validacija i test: NLL cele sedmorke.
Ovo je moja prediktivna adaptacija Dirichletovih karaktera. Ne zavisi od tačnosti dokaza kvazi-Rimanove hipoteze.


Posebnost V1: dve sedmorke sa istim proizvodom modulo 41 mogu imati različite verovatnoće jer se njihove kompleksne amplitude sabiraju pre kvadriranja modula.

Qiskit učestvuje u svakoj validacionoj, test i NEXT predikciji. 
Klasični deo uči kompleksne korelacije, računa normalizaciju i pronalazi globalni maksimum.

Matematički sam pregledao konstrukciju i hronologiju. 
Ugrađene provere uključuju poređenje Qiskit transformacije sa direktnim matematičkim izrazom i proveru ukupne verovatnoće preko svih 15.380.937 sedmorki.
"""
