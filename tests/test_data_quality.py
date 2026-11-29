import pandas as pd
from validation.data_quality import assess_data_quality

def test_data_quality_detects_duplicates_and_missing():
    df = pd.DataFrame({"x":[1,1,None], "target":[0,0,1]})
    result = assess_data_quality(df, "target")
    assert result["duplicate_rows"] == 1
    assert result["missing_cells"] == 1
    assert result["target_present"] is True
