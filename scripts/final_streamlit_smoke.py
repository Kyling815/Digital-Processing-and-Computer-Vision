"""Run real Streamlit script reruns through AppTest on fixed development cases."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit
from streamlit.testing.v1 import AppTest


def main():
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=40).run()
    assert not at.exception
    at.radio[0].set_value('Processed dataset').run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception and at.session_state['scan_result'].success and len(at.success)==1
    success={'status':at.session_state['scan_result'].reason_code or 'SUCCESS','success_messages':len(at.success)}
    target=next(option for option in at.selectbox[0].options if 'background04_datasheet003_f0021' in str(option))
    at.selectbox[0].set_value(target).run()
    at.selectbox[1].set_value('A9-S').run()
    at.button[0].click().run()
    assert not at.exception and at.session_state['scan_result'].reason_code=='REVIEW_REQUIRED'
    assert len(at.success)==0 and len(at.warning)>=1 and at.session_state['scan_result'].corrected_image is None
    review={'status':'REVIEW_REQUIRED','warning_messages':len(at.warning),'completed_scan':False}
    at.selectbox[1].set_value('A8-R').run()
    at.button[0].click().run()
    assert not at.exception and at.session_state['scan_result'].reason_code=='LOW_QUALITY_CANDIDATE'
    assert len(at.success)==0 and len(at.error)>=1 and at.session_state['scan_result'].corrected_image is None
    rejection={'status':'LOW_QUALITY_CANDIDATE','error_messages':len(at.error),'completed_scan':False}
    report={'status':'PASS','streamlit_version':streamlit.__version__,
            'cases':{'success':success,'review':review,'rejection':rejection},
            'source':'fixed development images; no historical-test selection'}
    output=Path('results/final_validation/streamlit_smoke.json');output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
