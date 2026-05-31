import static_defines as sd


def treat_commas(nitida=None):
    """
    Treat commas as a separator in numeric values (eg. 23,4 instead of 23.4).

    return features to exclude and the treated database
    """
    if nitida is None:
        nitida = sd.load_nitida()

    treated_nitida_1 = nitida.copy()
    features_exclude = []

    for item in [
        "Peso.ATUAL.estudante", "idade.gestacional", "Altura.ATUAL.estudante",
        "cigarros.por.dia", "HF.1grau.Transtornos", "HF.2grau.Transtornos",
        "HD.prévia.paciente.1", "Medicação.Descrição", "CCEB_Classe.2008",
        "CCEB.2015_Classe", "BDI.mãe.16", "BDI.mãe.18", "IGT_Baralho_vantajoso",
    ]:
        try:
            treated_nitida_1[item] = nitida[item].str.replace(",", ".").astype(float)
        except Exception:
            features_exclude.append(item)

    return features_exclude, treated_nitida_1


def exclude_columns(features_exclude, treated_nitida_1, nitida=None):
    """
    Exclude features and questionaires that are deemed unusable.
    Applies One Hot Encoding.

    returns treated database
    """
    if nitida is None:
        nitida = sd.load_nitida()

    exclude = []
    for item in sd.EXCLUDE + sd.LONG_QUESTIONAIRES + sd.FAMILY_DATA + sd.DATES + sd.SUMS + features_exclude:
        exclude = [*exclude, *nitida.filter(regex=item).columns]

    exclude_socials = exclude.copy()
    for item in sd.SOCIAL_DATA:
        exclude_socials = [*exclude_socials, *nitida.filter(regex=item).columns]

    treated_nitida_2 = treated_nitida_1.drop(exclude_socials, axis=1)

    IDATE_columns = treated_nitida_2.dropna(axis=1).drop("TDAH", axis=1).columns
    treated_nitida_2[IDATE_columns] = treated_nitida_2[IDATE_columns] - 1

    treated_nitida_socials = treated_nitida_2

    from preprocessing import OHEDatabase

    present_categorical = [item for item in sd.CATEGORICAL if item not in exclude_socials]
    for item in present_categorical:
        if item in treated_nitida_socials.columns.values:
            treated_nitida_socials = OHEDatabase(item, treated_nitida_socials, debug=True)
        else:
            print(item + " social not present")

    return treated_nitida_socials
