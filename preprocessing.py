import pandas as pd

import feature_selection as fs
import static_defines as sd
import treatment


def OHEDatabase(column, database, debug=False):
    """Apply one-hot encoding to a categorical column; returns a copy of the database."""
    database_cpy = database.copy()
    dummies = pd.get_dummies(database_cpy[column], prefix=column)
    database_cpy = database_cpy.drop([column], axis=1)
    database_cpy = database_cpy.join(dummies)

    if debug:
        dummies_columns = dummies.columns.values
        print("column remains in the database: " + str(column in database_cpy.columns))
        novas_columns = database_cpy.columns.values
        print("All columns have been added: " + str(all(item in novas_columns for item in dummies_columns)))
    return database_cpy


def run_preprocessing(nitida=None):
    """
    Full preprocessing chain for the full-questionnaire pipeline.

    Returns the treated DataFrame used by interpretation_application.ipynb.
    """
    if nitida is None:
        nitida = sd.load_nitida()

    features_exclude, treated_nitida = treatment.treat_commas(nitida=nitida)
    treated_nitida_socials = treatment.exclude_columns(
        features_exclude, treated_nitida, nitida=nitida
    )
    treated_nitida_socials = fs.select_especialist_questinaires(treated_nitida_socials)
    return treated_nitida_socials
