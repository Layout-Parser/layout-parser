from layoutparser import TesseractAgent, TesseractFeatureType


def test_tesseract_paragraph_keeps_tsv_bounds(monkeypatch):
    tsv = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
        "left\ttop\twidth\theight\tconf\ttext\n"
        "3\t1\t1\t1\t0\t0\t10\t10\t120\t20\t-1\t\n"
        "5\t1\t1\t1\t1\t1\t10\t10\t20\t20\t99\tNA\n"
        "5\t1\t1\t1\t1\t2\t110\t10\t20\t20\t99\t42\n"
    )
    monkeypatch.setattr("pytesseract.image_to_data", lambda *args, **kwargs: tsv)
    monkeypatch.setattr("pytesseract.image_to_string", lambda *args, **kwargs: "NA 42")

    agent = TesseractAgent()
    response = agent.detect(None, return_response=True)
    assert response["data"]["text"].tolist() == ["", "NA", "42"]
    paragraphs = agent.gather_data(response, TesseractFeatureType.PARA)
    assert len(paragraphs) == 1
    assert paragraphs[0].coordinates == (10, 10, 130, 30)
