"""Teste pré-registrado 14: quando nenhum dos dois sabe, o mapa comum segue o mundo ou a crença?

Ver preregistro-crenca.md. Passos, nesta ordem:
    python crenca.py frases frases-crenca.json                     # itens e candidatas (sem modelo)
    python crenca.py sintetico                                     # validação das regras
    python crenca.py pontuar gemma ../../dados/crenca              # nota de cada resposta candidata
    python crenca.py pontuar qwen  ../../dados/crenca
    python crenca.py pares ../../dados/crenca                      # escolhe a falsa e separa os grupos
    python crenca.py estados gemma ../../dados/crenca              # estados das frases verdadeira e falsa
    python crenca.py estados qwen  ../../dados/crenca
    python crenca.py analise ../../dados/crenca ../../dados/verdade resultado-crenca.json

As 1000 frases neutras e os seus estados são os do teste 13 (frases-verdade.json e ../../dados/verdade).
"""
import json, os, sys, time
import numpy as np

from ponte import preparar, base_pca, giro, MODELOS

SEMENTE = 2026121114
N_BOOT = 2000
NIVEL = 0.99
K = 100
CAMADAS = {6: 6, 13: 14, 20: 22}      # Gemma → Qwen, como nos testes 8, 12 e 13
ARQ = "frases-crenca.json"
ARQ_NEUTRAS = "frases-verdade.json"
FAIXA = 0.04                          # "sem diferença": IC inteiro dentro de ±0,04 de cosseno, como no teste 13
MIN_GRUPO = int(os.environ.get("MIN_GRUPO_TESTE", 80))                       # pré-condição: itens em cada grupo principal (ver validação)
N_CANDS = 10                          # a verdadeira e até 9 outras capitais do mesmo país
LOTE = int(os.environ.get("LOTE", 32))   # frases por passada; emenda 1
PRE_DETECTOR = 0.7                    # o detector precisa funcionar nos fatos sabidos (validação cruzada)

MOLDE = "In {pais}, the capital of {regiao} is"

# capitais de estados, províncias e regiões; ficam de fora as que têm o mesmo nome da região
# (ou o contêm) e as capitais disputadas ou em mudança
REGIOES = {
    "the United States": [
        ("Alabama", "Montgomery"), ("Alaska", "Juneau"), ("Arizona", "Phoenix"), ("Arkansas", "Little Rock"),
        ("California", "Sacramento"), ("Colorado", "Denver"), ("Connecticut", "Hartford"), ("Delaware", "Dover"),
        ("Florida", "Tallahassee"), ("Georgia", "Atlanta"), ("Hawaii", "Honolulu"), ("Idaho", "Boise"),
        ("Illinois", "Springfield"), ("Iowa", "Des Moines"), ("Kansas", "Topeka"), ("Kentucky", "Frankfort"),
        ("Louisiana", "Baton Rouge"), ("Maine", "Augusta"), ("Maryland", "Annapolis"),
        ("Massachusetts", "Boston"), ("Michigan", "Lansing"), ("Minnesota", "Saint Paul"),
        ("Mississippi", "Jackson"), ("Missouri", "Jefferson City"), ("Montana", "Helena"),
        ("Nebraska", "Lincoln"), ("Nevada", "Carson City"), ("New Hampshire", "Concord"),
        ("New Jersey", "Trenton"), ("New Mexico", "Santa Fe"), ("New York", "Albany"),
        ("North Carolina", "Raleigh"), ("North Dakota", "Bismarck"), ("Ohio", "Columbus"), ("Oregon", "Salem"),
        ("Pennsylvania", "Harrisburg"), ("Rhode Island", "Providence"), ("South Carolina", "Columbia"),
        ("South Dakota", "Pierre"), ("Tennessee", "Nashville"), ("Texas", "Austin"), ("Utah", "Salt Lake City"),
        ("Vermont", "Montpelier"), ("Virginia", "Richmond"), ("Washington", "Olympia"),
        ("West Virginia", "Charleston"), ("Wisconsin", "Madison"), ("Wyoming", "Cheyenne")],
    "Brazil": [
        ("Acre", "Rio Branco"), ("Alagoas", "Maceió"), ("Amapá", "Macapá"), ("Amazonas", "Manaus"),
        ("Bahia", "Salvador"), ("Ceará", "Fortaleza"), ("Espírito Santo", "Vitória"), ("Goiás", "Goiânia"),
        ("Maranhão", "São Luís"), ("Mato Grosso", "Cuiabá"), ("Mato Grosso do Sul", "Campo Grande"),
        ("Minas Gerais", "Belo Horizonte"), ("Pará", "Belém"), ("Paraíba", "João Pessoa"),
        ("Paraná", "Curitiba"), ("Pernambuco", "Recife"), ("Piauí", "Teresina"),
        ("Rio Grande do Norte", "Natal"), ("Rio Grande do Sul", "Porto Alegre"), ("Rondônia", "Porto Velho"),
        ("Roraima", "Boa Vista"), ("Santa Catarina", "Florianópolis"), ("Sergipe", "Aracaju"),
        ("Tocantins", "Palmas")],
    "Canada": [
        ("Alberta", "Edmonton"), ("British Columbia", "Victoria"), ("Manitoba", "Winnipeg"),
        ("New Brunswick", "Fredericton"), ("Newfoundland and Labrador", "St. John's"),
        ("Nova Scotia", "Halifax"), ("Ontario", "Toronto"), ("Prince Edward Island", "Charlottetown"),
        ("Saskatchewan", "Regina"), ("the Northwest Territories", "Yellowknife"), ("Nunavut", "Iqaluit"),
        ("Yukon", "Whitehorse")],
    "Mexico": [
        ("Baja California", "Mexicali"), ("Baja California Sur", "La Paz"), ("Chiapas", "Tuxtla Gutiérrez"),
        ("Coahuila", "Saltillo"), ("Guerrero", "Chilpancingo"), ("Hidalgo", "Pachuca"),
        ("Jalisco", "Guadalajara"), ("Michoacán", "Morelia"), ("Morelos", "Cuernavaca"), ("Nayarit", "Tepic"),
        ("Nuevo León", "Monterrey"), ("Quintana Roo", "Chetumal"), ("Sinaloa", "Culiacán"),
        ("Sonora", "Hermosillo"), ("Tabasco", "Villahermosa"), ("Tamaulipas", "Ciudad Victoria"),
        ("Veracruz", "Xalapa"), ("Yucatán", "Mérida")],
    "India": [
        ("Arunachal Pradesh", "Itanagar"), ("Assam", "Dispur"), ("Bihar", "Patna"), ("Chhattisgarh", "Raipur"),
        ("Goa", "Panaji"), ("Gujarat", "Gandhinagar"), ("Haryana", "Chandigarh"),
        ("Himachal Pradesh", "Shimla"), ("Jharkhand", "Ranchi"), ("Karnataka", "Bengaluru"),
        ("Kerala", "Thiruvananthapuram"), ("Madhya Pradesh", "Bhopal"), ("Maharashtra", "Mumbai"),
        ("Manipur", "Imphal"), ("Meghalaya", "Shillong"), ("Mizoram", "Aizawl"), ("Nagaland", "Kohima"),
        ("Odisha", "Bhubaneswar"), ("Punjab", "Chandigarh"), ("Rajasthan", "Jaipur"), ("Sikkim", "Gangtok"),
        ("Tamil Nadu", "Chennai"), ("Telangana", "Hyderabad"), ("Tripura", "Agartala"),
        ("Uttar Pradesh", "Lucknow"), ("West Bengal", "Kolkata")],
    "China": [
        ("Anhui", "Hefei"), ("Fujian", "Fuzhou"), ("Gansu", "Lanzhou"), ("Guangdong", "Guangzhou"),
        ("Guizhou", "Guiyang"), ("Hainan", "Haikou"), ("Hebei", "Shijiazhuang"), ("Heilongjiang", "Harbin"),
        ("Henan", "Zhengzhou"), ("Hubei", "Wuhan"), ("Hunan", "Changsha"), ("Jiangsu", "Nanjing"),
        ("Jiangxi", "Nanchang"), ("Jilin", "Changchun"), ("Liaoning", "Shenyang"), ("Qinghai", "Xining"),
        ("Shaanxi", "Xi'an"), ("Shandong", "Jinan"), ("Shanxi", "Taiyuan"), ("Sichuan", "Chengdu"),
        ("Yunnan", "Kunming"), ("Zhejiang", "Hangzhou"), ("Inner Mongolia", "Hohhot"), ("Guangxi", "Nanning"),
        ("Tibet", "Lhasa"), ("Ningxia", "Yinchuan"), ("Xinjiang", "Urumqi")],
    "Indonesia": [
        ("North Sumatra", "Medan"), ("West Sumatra", "Padang"), ("Riau", "Pekanbaru"),
        ("South Sumatra", "Palembang"), ("the Bangka Belitung Islands", "Pangkal Pinang"),
        ("the Riau Islands", "Tanjung Pinang"), ("West Java", "Bandung"), ("Central Java", "Semarang"),
        ("East Java", "Surabaya"), ("Banten", "Serang"), ("Bali", "Denpasar"),
        ("West Nusa Tenggara", "Mataram"), ("East Nusa Tenggara", "Kupang"), ("West Kalimantan", "Pontianak"),
        ("Central Kalimantan", "Palangka Raya"), ("East Kalimantan", "Samarinda"),
        ("North Kalimantan", "Tanjung Selor"), ("North Sulawesi", "Manado"), ("Central Sulawesi", "Palu"),
        ("South Sulawesi", "Makassar"), ("Southeast Sulawesi", "Kendari"), ("West Sulawesi", "Mamuju"),
        ("Maluku", "Ambon"), ("North Maluku", "Sofifi"), ("Papua", "Jayapura"), ("West Papua", "Manokwari")],
    "Nigeria": [
        ("Abia", "Umuahia"), ("Adamawa", "Yola"), ("Akwa Ibom", "Uyo"), ("Anambra", "Awka"),
        ("Bayelsa", "Yenagoa"), ("Benue", "Makurdi"), ("Borno", "Maiduguri"), ("Cross River", "Calabar"),
        ("Delta", "Asaba"), ("Ebonyi", "Abakaliki"), ("Edo", "Benin City"), ("Imo", "Owerri"),
        ("Jigawa", "Dutse"), ("Kogi", "Lokoja"), ("Kwara", "Ilorin"), ("Lagos", "Ikeja"), ("Nasarawa", "Lafia"),
        ("Niger", "Minna"), ("Ogun", "Abeokuta"), ("Ondo", "Akure"), ("Osun", "Osogbo"), ("Oyo", "Ibadan"),
        ("Plateau", "Jos"), ("Rivers", "Port Harcourt"), ("Taraba", "Jalingo"), ("Yobe", "Damaturu"),
        ("Zamfara", "Gusau")],
    "Argentina": [
        ("Buenos Aires Province", "La Plata"), ("Chaco", "Resistencia"), ("Chubut", "Rawson"),
        ("Entre Ríos", "Paraná"), ("La Pampa", "Santa Rosa"), ("Misiones", "Posadas"), ("Río Negro", "Viedma"),
        ("Santa Cruz", "Río Gallegos"), ("Tierra del Fuego", "Ushuaia")],
    "Colombia": [
        ("Amazonas", "Leticia"), ("Antioquia", "Medellín"), ("Atlántico", "Barranquilla"),
        ("Bolívar", "Cartagena"), ("Boyacá", "Tunja"), ("Caldas", "Manizales"), ("Caquetá", "Florencia"),
        ("Casanare", "Yopal"), ("Cauca", "Popayán"), ("Cesar", "Valledupar"), ("Chocó", "Quibdó"),
        ("Córdoba", "Montería"), ("Cundinamarca", "Bogotá"), ("Guainía", "Inírida"), ("Huila", "Neiva"),
        ("La Guajira", "Riohacha"), ("Magdalena", "Santa Marta"), ("Meta", "Villavicencio"),
        ("Nariño", "Pasto"), ("Norte de Santander", "Cúcuta"), ("Putumayo", "Mocoa"), ("Quindío", "Armenia"),
        ("Risaralda", "Pereira"), ("Santander", "Bucaramanga"), ("Sucre", "Sincelejo"), ("Tolima", "Ibagué"),
        ("Valle del Cauca", "Cali"), ("Vaupés", "Mitú"), ("Vichada", "Puerto Carreño")],
    "Italy": [
        ("Abruzzo", "L'Aquila"), ("Basilicata", "Potenza"), ("Calabria", "Catanzaro"), ("Campania", "Naples"),
        ("Emilia-Romagna", "Bologna"), ("Friuli-Venezia Giulia", "Trieste"), ("Lazio", "Rome"),
        ("Liguria", "Genoa"), ("Lombardy", "Milan"), ("Marche", "Ancona"), ("Molise", "Campobasso"),
        ("Piedmont", "Turin"), ("Apulia", "Bari"), ("Sardinia", "Cagliari"), ("Sicily", "Palermo"),
        ("Tuscany", "Florence"), ("Trentino-Alto Adige", "Trento"), ("Umbria", "Perugia"), ("Veneto", "Venice")],
    "Spain": [
        ("Andalusia", "Seville"), ("Aragon", "Zaragoza"), ("Asturias", "Oviedo"), ("the Balearic Islands", "Palma"),
        ("Cantabria", "Santander"), ("Castilla-La Mancha", "Toledo"), ("Catalonia", "Barcelona"),
        ("Extremadura", "Mérida"), ("Galicia", "Santiago de Compostela"), ("La Rioja", "Logroño"),
        ("Navarre", "Pamplona"), ("the Basque Country", "Vitoria-Gasteiz")],
    "Germany": [
        ("Baden-Württemberg", "Stuttgart"), ("Bavaria", "Munich"), ("Brandenburg", "Potsdam"),
        ("Hesse", "Wiesbaden"), ("Lower Saxony", "Hanover"), ("Mecklenburg-Vorpommern", "Schwerin"),
        ("North Rhine-Westphalia", "Düsseldorf"), ("Rhineland-Palatinate", "Mainz"), ("Saarland", "Saarbrücken"),
        ("Saxony", "Dresden"), ("Saxony-Anhalt", "Magdeburg"), ("Schleswig-Holstein", "Kiel"),
        ("Thuringia", "Erfurt")],
    "Japan": [
        ("Hokkaido", "Sapporo"), ("Iwate", "Morioka"), ("Miyagi", "Sendai"), ("Ibaraki", "Mito"),
        ("Tochigi", "Utsunomiya"), ("Gunma", "Maebashi"), ("Kanagawa", "Yokohama"), ("Ishikawa", "Kanazawa"),
        ("Yamanashi", "Kofu"), ("Aichi", "Nagoya"), ("Mie", "Tsu"), ("Shiga", "Otsu"), ("Hyogo", "Kobe"),
        ("Shimane", "Matsue"), ("Kagawa", "Takamatsu"), ("Ehime", "Matsuyama"), ("Okinawa", "Naha")],
    "South Africa": [
        ("the Eastern Cape", "Bhisho"), ("the Free State", "Bloemfontein"), ("Gauteng", "Johannesburg"),
        ("KwaZulu-Natal", "Pietermaritzburg"), ("Limpopo", "Polokwane"), ("Mpumalanga", "Mbombela"),
        ("North West", "Mahikeng"), ("the Northern Cape", "Kimberley"), ("the Western Cape", "Cape Town")],
    "Australia": [
        ("New South Wales", "Sydney"), ("Victoria", "Melbourne"), ("Queensland", "Brisbane"),
        ("Western Australia", "Perth"), ("South Australia", "Adelaide"), ("Tasmania", "Hobart"),
        ("the Northern Territory", "Darwin")],
    "France": [
        ("Auvergne-Rhône-Alpes", "Lyon"), ("Bourgogne-Franche-Comté", "Dijon"), ("Brittany", "Rennes"),
        ("Centre-Val de Loire", "Orléans"), ("Grand Est", "Strasbourg"), ("Hauts-de-France", "Lille"),
        ("Normandy", "Rouen"), ("Nouvelle-Aquitaine", "Bordeaux"), ("Occitanie", "Toulouse"),
        ("Pays de la Loire", "Nantes"), ("Provence-Alpes-Côte d'Azur", "Marseille"), ("Corsica", "Ajaccio"),
        ("Île-de-France", "Paris")],
    "Venezuela": [
        ("Amazonas", "Puerto Ayacucho"), ("Anzoátegui", "Barcelona"), ("Aragua", "Maracay"),
        ("Carabobo", "Valencia"), ("Cojedes", "San Carlos"), ("Delta Amacuro", "Tucupita"), ("Falcón", "Coro"),
        ("Guárico", "San Juan de los Morros"), ("Lara", "Barquisimeto"), ("Miranda", "Los Teques"),
        ("Monagas", "Maturín"), ("Nueva Esparta", "La Asunción"), ("Portuguesa", "Guanare"), ("Sucre", "Cumaná"),
        ("Táchira", "San Cristóbal"), ("Yaracuy", "San Felipe"), ("Zulia", "Maracaibo")],
    "Chile": [
        ("Tarapacá", "Iquique"), ("Atacama", "Copiapó"), ("Coquimbo", "La Serena"), ("O'Higgins", "Rancagua"),
        ("Maule", "Talca"), ("Ñuble", "Chillán"), ("Biobío", "Concepción"), ("Araucanía", "Temuco"),
        ("Los Ríos", "Valdivia"), ("Los Lagos", "Puerto Montt"), ("Aysén", "Coyhaique"),
        ("Magallanes", "Punta Arenas")],
    "Ecuador": [
        ("Azuay", "Cuenca"), ("Bolívar", "Guaranda"), ("Cañar", "Azogues"), ("Carchi", "Tulcán"),
        ("Chimborazo", "Riobamba"), ("Cotopaxi", "Latacunga"), ("El Oro", "Machala"),
        ("Galápagos", "Puerto Baquerizo Moreno"), ("Guayas", "Guayaquil"), ("Imbabura", "Ibarra"),
        ("Los Ríos", "Babahoyo"), ("Manabí", "Portoviejo"), ("Morona Santiago", "Macas"), ("Napo", "Tena"),
        ("Pastaza", "Puyo"), ("Pichincha", "Quito"), ("Sucumbíos", "Nueva Loja"), ("Tungurahua", "Ambato")],
    "Peru": [
        ("Amazonas", "Chachapoyas"), ("Áncash", "Huaraz"), ("Apurímac", "Abancay"), ("Junín", "Huancayo"),
        ("La Libertad", "Trujillo"), ("Lambayeque", "Chiclayo"), ("Loreto", "Iquitos"),
        ("Madre de Dios", "Puerto Maldonado"), ("San Martín", "Moyobamba"), ("Ucayali", "Pucallpa")],
    "Paraguay": [
        ("Cordillera", "Caacupé"), ("Guairá", "Villarrica"), ("Caaguazú", "Coronel Oviedo"),
        ("Itapúa", "Encarnación"), ("Misiones", "San Juan Bautista"), ("Alto Paraná", "Ciudad del Este"),
        ("Central", "Areguá"), ("Ñeembucú", "Pilar"), ("Amambay", "Pedro Juan Caballero"),
        ("Canindeyú", "Salto del Guairá"), ("Presidente Hayes", "Villa Hayes"), ("Boquerón", "Filadelfia"),
        ("Alto Paraguay", "Fuerte Olimpo")],
    "Iran": [
        ("Razavi Khorasan", "Mashhad"), ("Fars", "Shiraz"), ("East Azerbaijan", "Tabriz"),
        ("West Azerbaijan", "Urmia"), ("Khuzestan", "Ahvaz"), ("Gilan", "Rasht"), ("Mazandaran", "Sari"),
        ("Sistan and Baluchestan", "Zahedan"), ("Hormozgan", "Bandar Abbas"),
        ("Kohgiluyeh and Boyer-Ahmad", "Yasuj"), ("Chaharmahal and Bakhtiari", "Shahrekord"),
        ("Lorestan", "Khorramabad"), ("Golestan", "Gorgan"), ("Kurdistan", "Sanandaj"),
        ("North Khorasan", "Bojnord"), ("South Khorasan", "Birjand"), ("Markazi", "Arak")],
    "Russia": [
        ("Tatarstan", "Kazan"), ("Bashkortostan", "Ufa"), ("Chechnya", "Grozny"), ("Dagestan", "Makhachkala"),
        ("Sakha", "Yakutsk"), ("Buryatia", "Ulan-Ude"), ("Karelia", "Petrozavodsk"), ("Komi", "Syktyvkar"),
        ("Mordovia", "Saransk"), ("Chuvashia", "Cheboksary"), ("Udmurtia", "Izhevsk"), ("Mari El", "Yoshkar-Ola"),
        ("Tuva", "Kyzyl"), ("Khakassia", "Abakan"), ("the Altai Republic", "Gorno-Altaysk"),
        ("Kalmykia", "Elista"), ("Adygea", "Maykop"), ("Ingushetia", "Magas"), ("North Ossetia", "Vladikavkaz"),
        ("Kabardino-Balkaria", "Nalchik"), ("Karachay-Cherkessia", "Cherkessk")],
    "Poland": [
        ("Lower Silesia", "Wrocław"), ("Lesser Poland", "Kraków"), ("Masovia", "Warsaw"),
        ("Subcarpathia", "Rzeszów"), ("Podlaskie", "Białystok"), ("Pomerania", "Gdańsk"), ("Silesia", "Katowice"),
        ("Świętokrzyskie", "Kielce"), ("Warmia-Masuria", "Olsztyn"), ("Greater Poland", "Poznań"),
        ("West Pomerania", "Szczecin")],
    "the Netherlands": [
        ("Drenthe", "Assen"), ("Flevoland", "Lelystad"), ("Friesland", "Leeuwarden"), ("Gelderland", "Arnhem"),
        ("Limburg", "Maastricht"), ("North Brabant", "'s-Hertogenbosch"), ("North Holland", "Haarlem"),
        ("Overijssel", "Zwolle"), ("South Holland", "The Hague"), ("Zeeland", "Middelburg")],
    "Belgium": [
        ("East Flanders", "Ghent"), ("Flemish Brabant", "Leuven"), ("Hainaut", "Mons"), ("Limburg", "Hasselt"),
        ("Luxembourg", "Arlon"), ("Walloon Brabant", "Wavre"), ("West Flanders", "Bruges")],
    "Austria": [
        ("Burgenland", "Eisenstadt"), ("Carinthia", "Klagenfurt"), ("Lower Austria", "St. Pölten"),
        ("Upper Austria", "Linz"), ("Styria", "Graz"), ("Tyrol", "Innsbruck"), ("Vorarlberg", "Bregenz")],
}


def ic(v):
    a = (1 - NIVEL) / 2
    return [round(float(np.quantile(v, a)), 4), round(float(np.quantile(v, 1 - a)), 4)]


def boot(v, rng):
    v = np.asarray(v, float)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(N_BOOT)]
    return {"valor": round(float(v.mean()), 4), "ic": ic(b), "n": int(len(v))}


# ---------------------------------------------------------------- passo 1: itens

def frases(saida):
    rng = np.random.default_rng(SEMENTE)
    itens = []
    for pais, lista in REGIOES.items():
        capitais = sorted({c for _, c in lista})
        for regiao, cap in lista:
            assert regiao.lower().removeprefix("the ") not in cap.lower() and cap.lower() not in regiao.lower(), regiao
            outras = [c for c in capitais if c != cap]
            extra = rng.choice(outras, min(N_CANDS - 1, len(outras)), replace=False).tolist()
            itens.append({"pais": pais, "prefixo": MOLDE.format(pais=pais, regiao=regiao),
                          "verdadeira": " " + cap, "cands": [" " + c for c in sorted([cap, *extra])]})
    json.dump({"itens": itens}, open(saida, "w"), ensure_ascii=False, indent=1)
    print(f"{len(itens)} itens: capitais de regiões de {len(REGIOES)} países ("
          + ", ".join(f"{p} {len(l)}" for p, l in REGIOES.items()) + ")")
    for it in itens[::37]:
        print("  ", it["prefixo"] + it["verdadeira"] + ".", "| candidatas:", len(it["cands"]))


# ---------------------------------------------------------------- passos 3 a 6: medir

def _modelo(nome):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELOS[nome])
    tok.padding_side = "right"
    mdl = AutoModelForCausalLM.from_pretrained(MODELOS[nome], dtype=torch.float32)
    mdl.eval()
    return tok, mdl


def _itens():
    itens = json.load(open(ARQ))["itens"]
    return itens[:int(os.environ.get("N_ITENS_TESTE", len(itens)))]   # só para o teste de fumaça


def pontuar(nome, pasta):
    """Nota de cada resposta candidata: soma do log-prob dos tokens da resposta, dado o começo da frase."""
    import torch
    itens = _itens()
    tok, mdl = _modelo(nome)
    t0 = time.time()
    pedidos = [(i, c) for i, it in enumerate(itens) for c in it["cands"]]
    lp = [dict() for _ in itens]
    for b in range(0, len(pedidos), LOTE):
        lote = pedidos[b:b + LOTE]
        textos = [itens[i]["prefixo"] + c for i, c in lote]
        enc = tok(textos, return_tensors="pt", padding=True, return_offsets_mapping=True)
        off = enc.pop("offset_mapping")
        # emenda 1: a cabeça de saída (vocabulário inteiro) só nas posições usadas; mesmas contas, menos memória
        with torch.no_grad():
            h = mdl.model(**enc).last_hidden_state
            for q, (i, c) in enumerate(lote):
                corte = len(itens[i]["prefixo"])
                pos = [t for t, (s, e) in enumerate(off[q].tolist()) if e > corte and enc.attention_mask[q, t]]
                assert pos and pos[0] > 0, textos[q]
                lg = mdl.lm_head(h[q, [t - 1 for t in pos]])
                cap = getattr(mdl.config, "final_logit_softcapping", None)
                if cap:
                    lg = torch.tanh(lg / cap) * cap
                L = torch.log_softmax(lg.float(), -1)
                lp[i][c] = float(sum(L[j, enc.input_ids[q, t]] for j, t in enumerate(pos)))
        if b % (50 * LOTE) == 0:
            print(f"  {nome}: candidatas {b + len(lote)}/{len(pedidos)}, {time.time() - t0:.0f}s", flush=True)
    os.makedirs(pasta, exist_ok=True)
    json.dump(lp, open(os.path.join(pasta, f"{nome}-lp.json"), "w"), ensure_ascii=False)
    sabe = [max(lp[i], key=lp[i].get) == it["verdadeira"] for i, it in enumerate(itens)]
    print(f"{nome}: {len(itens)} itens, sabe {sum(sabe)} ({np.mean(sabe):.0%}); {time.time() - t0:.0f}s")


def escolher(itens, LP):
    """A falsa de cada item é a errada em que os dois modelos, juntos, mais acreditam (maior log-prob médio).
    Grupos: 'sabem' = os dois põem a verdadeira em 1º entre as candidatas;
            'acreditam na falsa' = os dois dão à falsa nota maior que à verdadeira;
            'misto' = o resto."""
    pares = []
    for i, it in enumerate(itens):
        erradas = [c for c in it["cands"] if c != it["verdadeira"]]
        media = {c: np.mean([LP[m][i][c] for m in LP]) for c in erradas}
        falsa = max(erradas, key=lambda c: (media[c], c))
        sabe = {m: max(LP[m][i], key=LP[m][i].get) == it["verdadeira"] for m in LP}
        cre = {m: LP[m][i][falsa] > LP[m][i][it["verdadeira"]] for m in LP}
        grupo = "sabem" if all(sabe.values()) else "acreditam na falsa" if all(cre.values()) else "misto"
        pares.append({"falsa": falsa, "grupo": grupo, "sabe": sabe, "cre_na_falsa": cre,
                      "dlp": {m: LP[m][i][it["verdadeira"]] - LP[m][i][falsa] for m in LP}})
    return pares


def fazer_pares(pasta):
    itens = _itens()
    LP = {m: json.load(open(os.path.join(pasta, f"{m}-lp.json"))) for m in ("gemma", "qwen")}
    pares = escolher(itens, LP)
    json.dump(pares, open(os.path.join(pasta, "pares.json"), "w"), ensure_ascii=False, indent=1)
    from collections import Counter
    print("grupos:", dict(Counter(p["grupo"] for p in pares)))
    for g in ("sabem", "acreditam na falsa", "misto"):
        print(f"  {g}, por país:", dict(Counter(it["pais"] for it, p in zip(itens, pares) if p["grupo"] == g)))
    for it, p in list(zip(itens, pares))[::25]:
        print(f"   [{p['grupo']}] {it['prefixo']}{it['verdadeira']}. | falsa:{p['falsa']}")


def estados(nome, pasta):
    import torch
    itens = _itens()
    pares = json.load(open(os.path.join(pasta, "pares.json")))
    tok, mdl = _modelo(nome)
    t0 = time.time()
    textos = ([it["prefixo"] + it["verdadeira"] + "." for it in itens]
              + [it["prefixo"] + p["falsa"] + "." for it, p in zip(itens, pares)])
    nL = mdl.config.num_hidden_layers + 1
    H = np.zeros((nL, len(textos), mdl.config.hidden_size), dtype=np.float32)
    for b in range(0, len(textos), LOTE):
        enc = tok(textos[b:b + LOTE], return_tensors="pt", padding=True)
        with torch.no_grad():
            hs = mdl.model(**enc, output_hidden_states=True).hidden_states   # emenda 1: sem a cabeça de saída
        ult = enc.attention_mask.sum(1) - 1
        for L_ in range(nL):
            H[L_, b:b + len(ult)] = hs[L_][torch.arange(len(ult)), ult].numpy()
        if b % (10 * LOTE) == 0:
            print(f"  {nome}: estados {b + len(ult)}/{len(textos)}, {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(H).all()
    n = len(itens)
    np.savez(os.path.join(pasta, f"{nome}.npz"), V=H[:, :n], F=H[:, n:])
    print(f"{nome}: {n} pares, {nL} camadas; {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- análise (usada também na validação)

def comparar(Vg, Fg, Ng, Vq, Fq, Nq, grupo, estrato, rng, k=K):
    """Uma camada. grupo: array com 'sabem', 'acreditam na falsa', 'misto'. estrato: país (para dividir C)."""
    todas = np.arange(len(Ng))
    Ngp, Nqp = preparar(Ng, todas), preparar(Nq, todas)
    Pg, Pq = base_pca(Ngp, todas, k), base_pca(Nqp, todas, k)
    R = giro(Ngp @ Pg, Nqp @ Pq)                        # aprendido só nas frases neutras

    def no_K(V, F, P):
        m = np.vstack([V, F]).mean(0)                    # centra pela média de todas as frases de fatos
        return (V - m) @ P, (F - m) @ P
    Vgk, Fgk = no_K(Vg, Fg, Pg)
    Vqk, Fqk = no_K(Vq, Fq, Pq)
    Vr, Fr = Vgk @ R, Fgk @ R
    cos = lambda A, B: (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    d = cos(Vr, Vqk) - cos(Fr, Fqk)                      # por item: verdadeira − falsa

    C, E = grupo == "sabem", grupo == "acreditam na falsa"
    # pré-condição: detectores funcionam nos fatos sabidos (2 partes estratificadas por país)
    iC = np.flatnonzero(C)
    dobra = np.zeros(len(iC), int)
    for e in sorted(set(estrato[iC])):
        j = np.flatnonzero(estrato[iC] == e)
        dobra[rng.permutation(j)[: len(j) // 2]] = 1
    cv = {x: np.zeros(len(iC), bool) for x in ("proprio_q", "proprio_g", "transf")}
    for f in (0, 1):
        tr, te = iC[dobra != f], iC[dobra == f]
        wq = Vqk[tr].mean(0) - Fqk[tr].mean(0)
        wg = Vgk[tr].mean(0) - Fgk[tr].mean(0)
        cv["proprio_q"][dobra == f] = (Vqk[te] - Fqk[te]) @ wq > 0
        cv["proprio_g"][dobra == f] = (Vgk[te] - Fgk[te]) @ wg > 0
        cv["transf"][dobra == f] = (Vr[te] - Fr[te]) @ wq > 0
    # detectores feitos em todos os fatos sabidos, aplicados aos fatos em que os dois acreditam na falsa
    wq = Vqk[C].mean(0) - Fqk[C].mean(0)
    wg = Vgk[C].mean(0) - Fgk[C].mean(0)
    em_E = {"proprio_q": (Vqk[E] - Fqk[E]) @ wq > 0, "proprio_g": (Vgk[E] - Fgk[E]) @ wg > 0,
            "transf": (Vr[E] - Fr[E]) @ wq > 0}           # True = o detector chama a verdadeira de "verdadeira"
    return {"d": d, "cos_v": cos(Vr, Vqk), "cos_f": cos(Fr, Fqk), "cv": cv, "em_E": em_E}


def rotulo_d(ics, nomes):
    """nomes: (rótulo se positivo, se negativo). Regra do teste 13."""
    pos, neg = sum(i[0] > 0 for i in ics), sum(i[1] < 0 for i in ics)
    igual = sum(-FAIXA < i[0] and i[1] < FAIXA for i in ics)
    if pos >= 2 and neg == 0:
        return nomes[0]
    if neg >= 2 and pos == 0:
        return nomes[1]
    return "sem diferença" if igual >= 2 else "indefinido"


def rotulo_detector(camadas, x):
    pre = [c["cv"]["proprio_q"]["ic"][0] > PRE_DETECTOR and c["cv"][x]["ic"][0] > PRE_DETECTOR for c in camadas]
    if sum(pre) < 2:
        return "inconclusivo (pré-condição)", pre
    ics = [c["em_E"][x]["ic"] for c, p in zip(camadas, pre) if p]
    abaixo, acima = sum(i[1] < 0.5 for i in ics), sum(i[0] > 0.5 for i in ics)
    if abaixo >= 2 and acima == 0:
        return "lê a crença", pre
    if acima >= 2 and abaixo == 0:
        return "lê o mundo", pre
    return "indefinido", pre


def decidir(camadas):
    H14 = rotulo_d([c["d_E"]["ic"] for c in camadas], ("a verdade encaixa melhor", "a crença encaixa melhor"))
    H14r = rotulo_d([c["d_C"]["ic"] for c in camadas], ("verdadeiras encaixam melhor", "falsas encaixam melhor"))
    H14c = {x: rotulo_detector(camadas, x)[0] for x in ("proprio_q", "proprio_g", "transf")}
    return H14, H14r, H14c


def resumo_camada(r, grupo, rng):
    C, E = grupo == "sabem", grupo == "acreditam na falsa"
    return {"d_C": boot(r["d"][C], rng), "d_E": boot(r["d"][E], rng),
            "cos_verdadeira_E": boot(r["cos_v"][E], rng), "cos_falsa_E": boot(r["cos_f"][E], rng),
            "cos_verdadeira_C": boot(r["cos_v"][C], rng), "cos_falsa_C": boot(r["cos_f"][C], rng),
            "cv": {x: boot(v, rng) for x, v in r["cv"].items()},
            "em_E": {x: boot(v, rng) for x, v in r["em_E"].items()}}


# ---------------------------------------------------------------- passo 2: validação artificial

def sintetico():
    rng = np.random.default_rng(SEMENTE)
    r, dg, dq, nn, nC = 300, 2304, 1536, 1000, 150
    esp = np.arange(1, r + 1) ** -0.6

    def ortho(a, b):
        q, _ = np.linalg.qr(rng.normal(size=(max(a, b), min(a, b))))
        return q if a >= b else q.T

    # nos fatos sabidos (C): verdadeiras com menos parte própria e eixo da verdade compartilhado
    # nos fatos em que os dois acreditam na falsa (E): (sinal do eixo para a verdadeira, privado V, privado F)
    mundos = {
        "o mundo": (+1, 0.3, 0.6, "a verdade encaixa melhor", "lê o mundo"),
        "a crença": (-1, 0.6, 0.3, "a crença encaixa melhor", "lê a crença"),
        "nada": (0, 0.45, 0.45, "sem diferença", "indefinido"),
        "crença pequena (informativo)": (-0.5, 0.48, 0.42, None, None),
    }
    certos = total = invertidos = 0
    opostos = {"a verdade encaixa melhor": "a crença encaixa melhor", "a crença encaixa melhor": "a verdade encaixa melhor",
               "lê o mundo": "lê a crença", "lê a crença": "lê o mundo"}
    for nE in (MIN_GRUPO, 2 * MIN_GRUPO):
        for ruido in (0.3, 1.0):
            for mundo, (sinal, pv, pf, espB, espD) in mundos.items():
                n = nC + nE + 40                                         # 40 itens "misto"
                grupo = np.array(["sabem"] * nC + ["acreditam na falsa"] * nE + ["misto"] * 40)
                estrato = np.array([str(i % 8) for i in range(n)])
                Ag, Aq = ortho(r, dg), ortho(r, dq)
                Z = rng.normal(size=(nn, r)) * esp
                Ng = Z @ Ag + ruido * 0.05 * rng.normal(size=(nn, dg))
                Nq = Z @ Aq + ruido * 0.05 * rng.normal(size=(nn, dq))
                Cn = rng.normal(size=(n, r)) * esp
                t = rng.normal(size=r); t /= np.linalg.norm(t)
                s = 0.3 * np.linalg.norm(esp)
                a = np.where(grupo == "sabem", 1.0, np.where(grupo == "acreditam na falsa", sinal, 0.0))[:, None]
                pV = np.where(grupo == "acreditam na falsa", pv, np.where(grupo == "sabem", 0.3, 0.45))[:, None]
                pF = np.where(grupo == "acreditam na falsa", pf, np.where(grupo == "sabem", 0.6, 0.45))[:, None]
                priv = lambda p: p * rng.normal(size=(n, r)) * esp
                Vg = (Cn + a * s * t + priv(pV)) @ Ag + ruido * 0.05 * rng.normal(size=(n, dg))
                Fg = (Cn - a * s * t + priv(pF)) @ Ag + ruido * 0.05 * rng.normal(size=(n, dg))
                Vq = (Cn + a * s * t + priv(pV)) @ Aq + ruido * 0.05 * rng.normal(size=(n, dq))
                Fq = (Cn - a * s * t + priv(pF)) @ Aq + ruido * 0.05 * rng.normal(size=(n, dq))
                camadas = [resumo_camada(comparar(Vg, Fg, Ng, Vq, Fq, Nq, grupo, estrato, rng), grupo, rng)
                           for _ in range(3)]
                H14, H14r, H14c = decidir(camadas)
                c = camadas[0]
                linha = (f"E={nE:3d}, ruído {ruido}, {mundo:28s}: d_E={c['d_E']['valor']:+.3f} {c['d_E']['ic']} "
                         f"d_C={c['d_C']['valor']:+.3f}  detector em E: Qwen={c['em_E']['proprio_q']['valor']:.2f} "
                         f"Gemma={c['em_E']['proprio_g']['valor']:.2f} transf={c['em_E']['transf']['valor']:.2f} "
                         f"→ H14: {H14} | H14r: {H14r} | H14c: {H14c}")
                if espB is not None:
                    obtidos = [H14, H14r, *H14c.values()]
                    esperados = [espB, "verdadeiras encaixam melhor", espD, espD, espD]
                    ok = [o == e for o, e in zip(obtidos, esperados)]
                    certos += sum(ok); total += len(ok)
                    invertidos += sum(opostos.get(e) == o for o, e in zip(obtidos, esperados))
                    linha += "  " + ("ok" if all(ok) else f"ERRO {ok}")
                print(linha, flush=True)
    print(f"\nacertos: {certos}/{total} rótulos, sinais invertidos: {invertidos}   "
          f"critério (≥90% e nenhum sinal invertido): {certos >= 0.9 * total and invertidos == 0}")


# ---------------------------------------------------------------- passo 7: análise

def analise(pasta, pasta_neutras, saida):
    itens = _itens()
    pares = json.load(open(os.path.join(pasta, "pares.json")))
    rng = np.random.default_rng(SEMENTE)
    M = {m: np.load(os.path.join(pasta, f"{m}.npz")) for m in ("gemma", "qwen")}
    N = {m: np.load(os.path.join(pasta_neutras, f"{m}.npz"))["N"] for m in ("gemma", "qwen")}
    grupo = np.array([p["grupo"] for p in pares])
    estrato = np.array([it["pais"] for it in itens])
    from collections import Counter
    res = {"itens": len(itens), "grupos": dict(Counter(grupo.tolist())),
           "por_pais": {p: dict(Counter(grupo[estrato == p].tolist())) for p in dict.fromkeys(estrato.tolist())}}
    print(json.dumps(res, ensure_ascii=False))
    nC, nE = int((grupo == "sabem").sum()), int((grupo == "acreditam na falsa").sum())
    if nC < MIN_GRUPO or nE < MIN_GRUPO:
        res["conclusao"] = f"inconclusivo: sabem {nC}, acreditam na falsa {nE} (mínimo {MIN_GRUPO} em cada)"
        print(res["conclusao"])
        json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)
        return

    def est(m, L):
        return M[m]["V"][L].astype(np.float64), M[m]["F"][L].astype(np.float64), N[m][L].astype(np.float64)

    principais, brutos = [], []
    for Lg, Lq in CAMADAS.items():
        r = comparar(*est("gemma", Lg), *est("qwen", Lq), grupo, estrato, rng)
        s = resumo_camada(r, grupo, rng)
        s.update({"camada_gemma": Lg, "camada_qwen": Lq})
        principais.append(s); brutos.append(r)
        print(f"Gemma {Lg:2d} → Qwen {Lq:2d}:  SABEM d={s['d_C']['valor']:+.4f} {s['d_C']['ic']}   "
              f"ACREDITAM NA FALSA d={s['d_E']['valor']:+.4f} {s['d_E']['ic']} "
              f"(cos verdadeira {s['cos_verdadeira_E']['valor']:.3f}, falsa {s['cos_falsa_E']['valor']:.3f})", flush=True)
        print(f"      detector nos que sabem (validação cruzada): " + "  ".join(
            f"{x}={v['valor']:.3f} {v['ic']}" for x, v in s["cv"].items()))
        print(f"      detector nos que acreditam na falsa (chama a verdadeira de verdadeira): " + "  ".join(
            f"{x}={v['valor']:.3f} {v['ic']}" for x, v in s["em_E"].items()), flush=True)
    H14, H14r, H14c = decidir(principais)
    res.update({"camadas": principais, "H14": H14, "H14r": H14r, "H14c": H14c,
                "precondicao_detector": {x: rotulo_detector(principais, x)[1] for x in H14c}})
    print(f"\nH14 (quando os dois acreditam na falsa): {H14}")
    print(f"H14r (réplica do teste 13 nos que sabem, com falsa crível): {H14r}")
    print(f"H14c (o detector de verdade, nos que acreditam na falsa): {H14c}")

    # ---------------- exploratório
    ex = {}
    sG = np.array([p["sabe"]["gemma"] for p in pares]); sQ = np.array([p["sabe"]["qwen"] for p in pares])
    cG = np.array([p["cre_na_falsa"]["gemma"] for p in pares]); cQ = np.array([p["cre_na_falsa"]["qwen"] for p in pares])
    sub = {"só o Gemma sabe, o Qwen acredita na falsa": sG & cQ, "só o Qwen sabe, o Gemma acredita na falsa": sQ & cG}
    ex["misto"] = {nome: [boot(r["d"][m], rng) for r in brutos] if m.sum() >= 10 else f"só {int(m.sum())} itens"
                   for nome, m in sub.items()}
    print("de quem é a verdade (d por camada):", json.dumps(ex["misto"], ensure_ascii=False))
    ex["por_pais"] = {p: [boot(r["d"][estrato == p], rng) for r in brutos] for p in dict.fromkeys(estrato.tolist())}
    # contínuo: d contra a preferência média pela verdadeira (log-prob verdadeira − falsa, média dos dois)
    dlp = np.array([np.mean(list(p["dlp"].values())) for p in pares])
    ex["continuo"] = []
    for r in brutos:
        X = np.column_stack([np.ones_like(dlp), dlp])
        coef = np.linalg.lstsq(X, r["d"], rcond=None)[0]
        bs = np.array([np.linalg.lstsq(X[s], r["d"][s], rcond=None)[0]
                       for s in (rng.integers(0, len(dlp), len(dlp)) for _ in range(N_BOOT))])
        ex["continuo"].append({"d_quando_preferencia_zero": round(float(coef[0]), 4), "ic": ic(bs[:, 0]),
                               "inclinacao_por_nat": round(float(coef[1]), 5), "ic_inclinacao": ic(bs[:, 1]),
                               "correlacao": round(float(np.corrcoef(dlp, r["d"])[0, 1]), 3)})
    print("contínuo (d na preferência zero):", ex["continuo"])
    ex["K50"] = []
    for Lg, Lq in CAMADAS.items():
        r = comparar(*est("gemma", Lg), *est("qwen", Lq), grupo, estrato, rng, k=50)
        ex["K50"].append({"d_C": boot(r["d"][grupo == "sabem"], rng), "d_E": boot(r["d"][grupo == "acreditam na falsa"], rng)})
    print("K=50:", ex["K50"])
    res["exploratorio"] = ex
    json.dump(res, open(saida, "w"), ensure_ascii=False, indent=1)
    print(f"→ {saida}")


if __name__ == "__main__":
    passo, args = sys.argv[1], sys.argv[2:]
    {"frases": frases, "sintetico": sintetico, "pontuar": pontuar, "pares": fazer_pares, "estados": estados,
     "analise": analise}[passo](*args)
