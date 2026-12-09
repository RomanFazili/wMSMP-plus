# Brand list derived from Wikipedia "List of television manufacturers"
# (https://en.wikipedia.org/wiki/List_of_television_manufacturers, fetched 2026-11-27),
# as cited by SAC 2015 ref [16] / SAC 2016. Each entry reduced to the name a TV title uses
# (corporate suffixes like "Electronics", "Corporation", "Inc." dropped), lowercased.
WIKI_BRANDS = """acer admiral aga aiwa akai alba amstrad andrea apex apple arcam arise audiovox avegon awa
baird bang&olufsen beko benq binatone blaupunkt bpl brionvega bush changhong chimei compal conar conrac
continental-edison cossor craig crosley curtis-mathes daewoo dell delmonico dumont durabrand durastar dynatron
english-electric ekco electrohome element emerson emi farnsworth ferguson ferranti finlux fisher fujitsu funai
geloso general-electric goodmans google gradiente graetz grundig haier hallicrafters hannspree heathkit hinari
hisense hitachi hoffman itel itt jensen jvc kec kenmore kent kolin kloss kogan kolster-brandes konka lanix
le.com lg lloyd's loewe luxor magnavox marantz marconiphone matsui memorex micromax metz mitsubishi mivar
motorola muntz murphy nec nokia nordmende onida orion packard-bell panasonic national pensonic philco philips
pioneer planar polaroid polytron proline proscan pye pyle quasar radioshack radiowealth rauland-borg rca
realistic rediffusion saba salora samsung sansui sanyo schneider seiki seleco setchell-carlson setron sharp
siemens singer skyworth sony soyo stromberg-carlson supersonic sylvania symphonic tandy tanin tatung tcl
technics teco teleavia telefunken teletronics thomson thorn toshiba tpv tp-vision ultra union
videocon videoton vizio vu walton westinghouse white-westinghouse xiaomi zanussi zenith zonda""".split()
# Dropped as title-matching tokens because they are ordinary words in TV titles,
# not brand mentions: "ultra" (Ultra HD), "union", "national", "realistic", "element" kept (brand in data).
EXCLUDED = {"ultra", "union", "national", "realistic"}
BRANDS = [b.replace('-', ' ').replace('&', ' & ') for b in WIKI_BRANDS if b not in EXCLUDED]
