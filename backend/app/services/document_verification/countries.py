"""Country / authority codes valid in an MRZ (ICAO Doc 9303 Part 3).

Stored locally on purpose: no lookup service, no extra dependency.
"""

# ISO 3166-1 alpha-3 country codes.
ISO_3166_ALPHA3 = frozenset("""
ABW AFG AGO AIA ALA ALB AND ARE ARG ARM ASM ATA ATF ATG AUS AUT AZE BDI BEL BEN
BES BFA BGD BGR BHR BHS BIH BLM BLR BLZ BMU BOL BRA BRB BRN BTN BVT BWA CAF CAN
CCK CHE CHL CHN CIV CMR COD COG COK COL COM CPV CRI CUB CUW CXR CYM CYP CZE DEU
DJI DMA DNK DOM DZA ECU EGY ERI ESH ESP EST ETH FIN FJI FLK FRA FRO FSM GAB GBR
GEO GGY GHA GIB GIN GLP GMB GNB GNQ GRC GRD GRL GTM GUF GUM GUY HKG HMD HND HRV
HTI HUN IDN IMN IND IOT IRL IRN IRQ ISL ISR ITA JAM JEY JOR JPN KAZ KEN KGZ KHM
KIR KNA KOR KWT LAO LBN LBR LBY LCA LIE LKA LSO LTU LUX LVA MAC MAF MAR MCO MDA
MDG MDV MEX MHL MKD MLI MLT MMR MNE MNG MNP MOZ MRT MSR MTQ MUS MWI MYS MYT NAM
NCL NER NFK NGA NIC NIU NLD NOR NPL NRU NZL OMN PAK PAN PCN PER PHL PLW PNG POL
PRI PRK PRT PRY PSE PYF QAT REU ROU RUS RWA SAU SDN SEN SGP SGS SHN SJM SLB SLE
SLV SMR SOM SPM SRB SSD STP SUR SVK SVN SWE SWZ SXM SYC SYR TCA TCD TGO THA TJK
TKL TKM TLS TON TTO TUN TUR TUV TWN TZA UGA UKR UMI URY USA UZB VAT VCT VEN VGB
VIR VNM VUT WLF WSM YEM ZAF ZMB ZWE
""".split())

# Codes ICAO uses in addition to (or instead of) ISO 3166 in travel documents.
ICAO_SPECIAL = frozenset({
    "D",  # Germany uses "D" (written "D<<" in the MRZ) instead of DEU
    "GBD", "GBN", "GBO", "GBP", "GBS",  # British overseas/territories citizens etc.
    "RKS",  # Kosovo
    "EUE",  # European Union
    "UNO", "UNA", "UNK",  # United Nations and its agencies
    "XBA", "XIM", "XCC", "XCE", "XCO", "XEC", "XPO", "XES", "XMP", "XOM", "XDC",  # other organisations
    "XXA",  # stateless person
    "XXB",  # refugee (1951 Convention)
    "XXC",  # refugee (other)
    "XXX",  # unspecified nationality
})

# The fictional state used in ICAO specimen documents. Only accepted when
# explicitly allowed (tests, demos), never in production.
SPECIMEN_CODES = frozenset({"UTO"})


def is_valid_code(code: str, *, allow_specimen: bool = False) -> bool:
    code = code.replace("<", "").upper()
    if allow_specimen and code in SPECIMEN_CODES:
        return True
    return code in ISO_3166_ALPHA3 or code in ICAO_SPECIAL
