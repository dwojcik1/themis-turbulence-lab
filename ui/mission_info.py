"""
The dialog about the THEMIS mission. Styles live in styles.py, diagrams in mission_svg.py.
"""

import streamlit as st


@st.dialog("THEMIS and ARTEMIS", width="large")
def view_mission_modal():
    """THEMIS mission details. Styles live in styles.py, diagrams in mission_svg.py."""
    from mission_svg import orbit_svg, artemis_svg

    st.markdown("""
    <p class="mission-lede">
        NASA's THEMIS mission (Time History of Events and Macroscale Interactions during Substorms) was built to
        find <strong>where and when substorms start</strong> in the magnetotail. Five identical probes, launched
        on 17 February 2007, lined up along the tail so that the order in which they saw a disturbance tells where
        it began. Since 2011 two of them orbit the Moon as ARTEMIS.
    </p>
    """, unsafe_allow_html=True)

    figures = [
        ("5", "", "Identical probes, launched 2007"),
        ("60", "R<sub>E</sub>", "ARTEMIS at the Moon, since 2011"),
        ("3", "s", "Spin period; ESA moments every spin"),
        ("8192", "/s", "Wave burst, SCM and EFI"),
    ]
    cells = "".join(f'<div class="mission-figure"><div class="value">{value}'
                    + (f'<span class="unit">{unit}</span>' if unit else "")
                    + f'</div><div class="label">{label}</div></div>' for value, unit, label in figures)
    st.markdown(f'<div class="mission-figures">{cells}</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="mission-diagrams">
        <figure class="mission-section">
            <h3>Orbits, 2007 to 2010</h3>
            {orbit_svg()}
            <figcaption>Apogees of about 30, 19 and 12 R<sub>E</sub> with periods of 4, 2 and 1 days, so the five
            probes line up along the tail every four days. Inner probes A, D and E still fly near-Earth orbits.
            Not to scale across the boundaries.</figcaption>
        </figure>
        <figure class="mission-section">
            <h3>ARTEMIS</h3>
            {artemis_svg()}
            <figcaption>Probes B and C were moved to lunar orbit in 2010 and 2011. Over each month they cross the
            solar wind, the magnetosheath and the distant tail, and two-point data resolve the lunar wake.
            Distances not to scale.</figcaption>
        </figure>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="mission-section">
        <h3>Instruments in This App</h3>
        <table class="mission-table">
            <thead><tr><th>Instrument</th><th>Measures</th><th>Survey</th><th>Fast survey, burst</th></tr></thead>
            <tbody>
                <tr><td>FGM</td><td>DC magnetic field</td><td>spin fit (3 to 4 s), 4 /s</td><td>128 /s</td></tr>
                <tr><td>SCM</td><td>AC magnetic field, waves</td><td></td><td>8 /s, 128 /s, 8192 /s</td></tr>
                <tr><td>EFI</td><td>Electric field</td><td>spin fit (3 to 4 s)</td><td>8 /s, 128 /s, 8192 /s</td></tr>
                <tr><td>ESA</td><td>Ion and electron moments and energy spectra, eV to about 30 keV</td><td>reduced, every spin</td><td>full and burst distributions</td></tr>
                <tr><td>STATE</td><td>Position</td><td>1 min</td><td></td></tr>
            </tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="mission-section">
        <h3>Science Objectives</h3>
        <ul class="grid-2">
            <li><strong>Substorm onset</strong> Whether a substorm starts with reconnection in the mid tail or with current disruption near Earth</li>
            <li><strong>Particle acceleration</strong> How storms and substorms energise radiation belt and ring current particles</li>
            <li><strong>Dayside coupling</strong> How the solar wind, the foreshock and the magnetosheath drive the magnetopause</li>
            <li><strong>Moon and solar wind</strong> With ARTEMIS: the lunar wake, the distant tail and solar wind turbulence</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Each entry is a peer-reviewed THEMIS or ARTEMIS result; links resolve via DOI.
    st.markdown("""
    <div class="mission-section">
        <h3>Selected THEMIS Results</h3>
        <ul class="grid-2">
            <li><strong>Tail reconnection triggers substorms</strong> The probe sequence shows reconnection in the mid tail before auroral intensification.
                <a href="https://doi.org/10.1126/science.1160495" target="_blank">Angelopoulos et al. 2008, Science</a></li>
            <li><strong>Dipolarization fronts</strong> A sharp earthward-moving front of enhanced B<sub>z</sub> seen in turn by the aligned probes.
                <a href="https://doi.org/10.1029/2009GL038980" target="_blank">Runov et al. 2009, GRL</a></li>
            <li><strong>Driver of pulsating aurora</strong> Chorus waves at the equator match pulsating auroral patches seen from the ground.
                <a href="https://doi.org/10.1126/science.1193186" target="_blank">Nishimura et al. 2010, Science</a></li>
            <li><strong>Magnetosheath jets</strong> A statistical study of anti-sunward high-speed jets in the subsolar magnetosheath.
                <a href="https://doi.org/10.5194/angeo-31-1877-2013" target="_blank">Plaschke et al. 2013, Ann. Geophys.</a></li>
            <li><strong>Plasma sheet turbulence</strong> Dipolarization and turbulence during a substorm in THEMIS data and global MHD simulations.
                <a href="https://doi.org/10.1002/2013JA019322" target="_blank">El-Alaoui et al. 2013, JGR</a></li>
            <li><strong>Lunar wake</strong> First ARTEMIS results: counter-streaming plasma populations refilling the wake behind the Moon.
                <a href="https://doi.org/10.1007/s11214-010-9738-8" target="_blank">Halekas et al. 2011, Space Sci. Rev.</a></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Close", width="stretch"):
        st.rerun()
