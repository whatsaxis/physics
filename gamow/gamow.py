"""
Tunnelling probability

Spontaneous nuclear fission cannot occur classically due to having to overcome the Coulomb barrier. However, it can occur
with quantum tunnelling.

This applet allows one to select an unstable isotope and it will check every known isotope for its probability
of overcoming the Coulomb barrier with quantum tunnelling. This is dependent on the mass of the particle, the
number of protons, and the energy released by the reaction.

It demonstrates that the alpha particle being He4 is the most likely decay by far!
"""


import csv
import math
from scipy.constants import physical_constants, epsilon_0, hbar, e, u as u_kg, eV, m_e

MeV_per_u = physical_constants['atomic mass constant energy equivalent in MeV'][0]   # MeV in 1u
J_per_MeV = 1e6 * eV       # J in 1 MeV


def atomic_to_nuclear_mass_u(atomic_mass_u, Z):
    """Helper to convert atomic mass to nuclear mass"""

    m_e_u = m_e / u_kg
    return atomic_mass_u - Z * m_e_u


isotopes = {}
with open('ame2020.csv', newline='') as csvfile:
    r = csv.reader(csvfile)
    header = next(r)

    for row in r:
        if not row or len(row) < 22:
            continue

        element = row[0]

        iN = int(row[1])
        iZ = int(row[2])
        iA = iN + iZ

        atomic_mass_u = float(row[21]) / 1e6
        nuclear_mass_u = atomic_to_nuclear_mass_u(atomic_mass_u, iZ)
        isotopes[(iN, iZ)] = {
            'element': element, 'N': iN, 'Z': iZ,
            'atomic_mass_u': atomic_mass_u,
            'nuclear_mass_u': nuclear_mass_u,
        }


"""
U238 used for this example since we know it decays by alpha
"""

parent_Z = 92
parent_A = 238

parent_N = parent_A - parent_Z

parent_nuclear_mass_u = isotopes[(parent_N, parent_Z)]['nuclear_mass_u']


results = []
for (iN, iZ), info in isotopes.items():

    # No point checking very large isotopes; checking till iron seems reasonable
    # We get
    #   ('234TH', 90, 2, 4.271092347355779, 0.07181137993898348, 664.7798842015327)
    #   ('4HE', 2, 90, 4.271092347347506, 4.1992809674086615, 664.7798842021766)
    # Which is just symmetric, since when a 4HE is released so is a 234TH
    if iZ > 26:
        break

    daughter_N = parent_N - iN
    daughter_Z = parent_Z - iZ
    if (daughter_N, daughter_Z) not in isotopes:
        """Isotope hasn't been found yet"""
        continue

    m_emit_u = info['nuclear_mass_u']  # emitted fragment nuclear mass (u)
    m_daughter_u = isotopes[(daughter_N, daughter_Z)]['nuclear_mass_u']
    m_parent_u = parent_nuclear_mass_u

    # Q = Mass defect * c^2
    Q_MeV = (m_parent_u - m_daughter_u - m_emit_u) * MeV_per_u
    if Q_MeV <= 0:
        """Not energetically allowed"""
        continue

    # Kinetic energy of emitted fragment (MeV)
    E_emit_MeV = Q_MeV * (m_daughter_u / (m_daughter_u + m_emit_u))

    # Convert KE to J
    E_emit_J = E_emit_MeV * J_per_MeV

    # Convert masses to kg
    m_emit_kg = m_emit_u * u_kg
    m_daughter_kg = m_daughter_u * u_kg

    # Coulomb potential factor B = Z1*Z2*e^2/(4*pi*eps0)
    # See: https://www.hep.phy.cam.ac.uk/~chpotter/particleandnuclearphysics/AppendixH.pdf
    B = (iZ * daughter_Z * e**2) / (4 * math.pi * epsilon_0)

    # Gamow factor
    G = (math.pi / 2.0) * (B / hbar) * math.sqrt(2.0 * m_emit_kg / E_emit_J)
    power = 2*G

    # Probability would be P_G = exp(-2G), but way too small for floating points

    results.append((info['element'], iZ, daughter_Z, Q_MeV, E_emit_MeV, power))

# Sort by descending probability
results.sort(key=lambda res: res[5])

for row in results[:20]:
    print(row)

"""
We get:

('4HE', 2, 90, 4.26982551539577, 4.198035435148715, 173.89274025139497)
('8BE', 4, 88, 7.849698938101016, 7.585731917777142, 357.7614873580471)
('12C', 6, 86, 18.560485737803877, 17.624842530060423, 421.2485193079912)

Even the second best option, Be8, is off by a factor of e^-184; effectively 0 probability!
(Powers are a bit large, but it's an approximation. The relative ORDER of the isotopes is there!)
"""