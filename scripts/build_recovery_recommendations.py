"""Record AI image observations separately from human confirmation ledger."""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.external_review_store import ROOT, read_candidates


# Each Open Images original file was opened individually. These are visual observations,
# not a human decision or a guarantee that a tiny paper object was not missed.
OBS = {
    '7716a0fa54a57081': 'Monitor and audio speakers; no loose paper apparent.',
    '8b031007bf62947a': 'Laptop screen and keyboard; no physical paper apparent.',
    'b461eb437bf426b3': 'CRT screen, player, and remote; no loose paper apparent.',
    '1bf773db87da415a': 'Digital computer desktop; no physical paper apparent.',
    '24e4a46f7ce04aa6': 'Audio studio monitors and console; no paper apparent.',
    '6be461921a2b69f1': 'Wooden chocolate gift boxes; printed product tags are packaging.',
    '0d8806337b963d80': 'Open wooden chest with coins and a flower; no paper apparent.',
    '5feee9cc4477d5bd': 'Cardboard bakery box with printed label; no separate paper document.',
    '2bca762eac2f0975': 'Woven storage boxes on white background; no paper apparent.',
    '72b13048f15f513c': 'Stacked clear storage boxes with product labels; no separate document apparent.',
    '66368d8f0c538ba7': 'Framed painting and unframed canvas in gallery; no text document.',
    '5f0057a0f18e4ffb': 'Ornate framed painting; no paper document apparent.',
    'd8fbeafad402da5b': 'Newspaper pages are mounted on gallery wall beside painting.',
    '1bd688207325716e': 'Four framed photographic prints; no text document apparent.',
    '117142f3ff2f20d1': 'Framed wall mirror with room reflection; no paper apparent.',
    '875a8143a53f6e9d': 'Outdoor electronic stage sign; no paper apparent.',
    '1920bcb71692fd81': 'Printed portrait poster and permit sheet attached to vehicle windscreen.',
    '6063972a8e6fd41f': 'Rooster photograph; proposed wall-sign category is wrong.',
    'aafb7abc9ff8126e': 'Printed video-game case; proposed wall-sign category is wrong.',
    '585e043e117e27fe': 'Outdoor stadium electronic sign; no paper apparent.',
    '308036688883a605': 'Conference room; possible small white sheet on left table.',
    '356ee35811299b3e': 'Person holds a printed record sleeve/poster; category and target scope unclear.',
    '003775320f1d6937': 'Small printed notice card stands behind roulette table.',
    '0c3faec726e97005': 'Table-tennis scene; no paper document apparent.',
    'c172c3a15f8062f9': 'Large hanging event banner; no separate paper sheet apparent.',
    'f5f77d3a50ea6e21': 'Computer monitor, keyboard, audio equipment; no paper apparent.',
    '8dfbdde8cf560c2e': 'Ticket vending machine with fixed printed instructions; no separate sheet apparent.',
    '00a36f96e31731c4': 'Several computer screens; no physical paper apparent.',
    '805c7d693fd2f5ba': 'Ubuntu printed booklet and shipping label are visible beside box.',
    'eb816b440550f451': 'Wooden storage chest; no paper apparent.',
    '6d4e234692694cd4': 'Metal storage appliance against white background; no paper.',
    '0bb193f2cf957fdd': 'Framed religious painting; no physical paper document apparent.',
    'c908e2f491cff5ed': 'Three framed artworks in gallery; no text document apparent.',
    '657079b4a2bd7cb4': 'Fixed illuminated advertisement panel; no loose paper.',
    '120aa891935c39e0': 'Digital CD-cover graphic; not a photographed wall sign.',
    'e66dd024287b0fba': 'Wall graffiti; no separate paper document.',
    '87e5617453c7d3fe': 'Large English printed conference poster mounted on board.',
    '53f9fa304263f470': 'Dresser and framed picture; no paper document apparent.',
    '0651ced5fb5f7a21': 'Couch and small side tables; no paper apparent.',
    'f0d789f5cf4d0040': 'White paper sheet lies on foreground table in workshop.',
    '2f441d1f99d1b54f': 'Tablet displaying an ebook; no physical book or paper.',
    '4c78cd030d7f408a': 'Vintage computer and blank CRT display; no paper.',
    '76c498327c03d528': 'Open equipment case; white sheets or packing material on floor at right.',
    '2de7e17a3840950b': 'Three open colored boxes; no paper document apparent.',
    '60ec7a80450e7f3f': 'Framed pictures in room; no text document apparent.',
    '3c02f16f6567141c': 'Cartoon screenshot, not a real-world photograph.',
    '134197013273c8e5': 'Physical English cookbook cover fills image; a target-like book.',
    '92c1cc1cb09fb643': 'Digitally mocked framed print; real-world photograph unclear.',
    '1b53e559845d6fa0': 'Chess score sheets or notepads lie on tables.',
    '0c5ceb0ef5b5a405': 'Outdoor wood construction scene; no paper apparent.',
}
EXCLUDE = {
    'd8fbeafad402da5b', '1920bcb71692fd81', '6063972a8e6fd41f',
    'aafb7abc9ff8126e', '003775320f1d6937', '805c7d693fd2f5ba',
    '120aa891935c39e0', '87e5617453c7d3fe', 'f0d789f5cf4d0040',
    '3c02f16f6567141c', '134197013273c8e5', '92c1cc1cb09fb643',
    '1b53e559845d6fa0',
}
UNCERTAIN = {'308036688883a605', '356ee35811299b3e', '76c498327c03d528'}

# Existing reserve originals were also opened individually. Newly appended test
# reserves remain unassessed until their own full-resolution inspection.
OI_RESERVE = {
    '0f731adcd7458c2b': ('ACCEPT_RECOMMENDED', 'Dog beside a television; no physical paper apparent.'),
    'c3585cbb08eac734': ('EXCLUDE_RECOMMENDED', 'Wooden box, but stacks of paper are visible in upper background.'),
    'a2f7ab86fb274aa0': ('UNCERTAIN', 'Framed photo collage with loose photographs; confirm no target document.'),
    'd989ba898a556309': ('EXCLUDE_RECOMMENDED', 'Bulletin board contains many physical paper notices.'),
    '3bbc38b3beafe343': ('EXCLUDE_RECOMMENDED', 'Empty bed; proposed table-surface category is wrong.'),
    '330cc7e286c669d7': ('ACCEPT_RECOMMENDED', 'Desktop monitor on desk; no paper apparent.'),
    'cc687f4313e3fa71': ('EXCLUDE_RECOMMENDED', 'Potted plant; proposed packaging-box category is wrong.'),
    'ab9b1e4579fd710b': ('ACCEPT_RECOMMENDED', 'Framed painting in room; no physical paper apparent.'),
    '083b651122889187': ('ACCEPT_RECOMMENDED', 'Outdoor billboard; no physical paper apparent.'),
    'd9ee0aa080c3f5a1': ('ACCEPT_RECOMMENDED', 'Meeting-room table; no paper apparent.'),
    '6937c7a81388921a': ('ACCEPT_RECOMMENDED', 'Physical television displaying video; no target paper apparent.'),
    'fbc241fda6a9c826': ('ACCEPT_RECOMMENDED', 'Projected game screen; no physical paper apparent.'),
    '42e4217f1202b8b2': ('ACCEPT_RECOMMENDED', 'Closed plain cardboard box; no physical paper apparent.'),
    '58294f055d174fb5': ('UNCERTAIN', 'Product boxes carry separate printed gift tags; adjudicate whether tags count as target paper.'),
    '712da76de77b7e92': ('UNCERTAIN', 'Framed miniature scene, not a typical framed picture; category needs confirmation.'),
    'ceb805357b4c4760': ('EXCLUDE_RECOMMENDED', 'Printed baby announcement card fills the scene.'),
    'c02e5d9e7b25e182': ('ACCEPT_RECOMMENDED', 'Physical STOP road sign; no paper apparent.'),
    '8f5951f5a1ad343b': ('EXCLUDE_RECOMMENDED', 'Digital game screenshot; wrong wall-sign condition and not a real scene photo.'),
    '3a20a0c9aeb09817': ('EXCLUDE_RECOMMENDED', 'Person assembling a table; small white paper visible against window.'),
    '9399ccb98175098c': ('EXCLUDE_RECOMMENDED', 'Restaurant tables carry menus or paper place settings.'),
    'e1bac7b81829ad6a': ('EXCLUDE_RECOMMENDED', 'Loose mounted photo print, not a framed rectangle condition.'),
    '898890757a38a6db': ('ACCEPT_RECOMMENDED', 'Framed gallery painting; no physical paper apparent.'),
    '6f03523065fa0ea5': ('ACCEPT_RECOMMENDED', 'Small laptop desk; no physical paper apparent.'),
    '61388499fbfcce50': ('ACCEPT_RECOMMENDED', 'Display table with clay objects; no paper apparent.'),
    'c2d21f63fc61294b': ('EXCLUDE_RECOMMENDED', 'Loose paper sheets visible on sofa behind table.'),
    '5f41c44c3d8efcd8': ('ACCEPT_RECOMMENDED', 'Wooden bedside table; hanging product tag is not a target document.'),
    '9dc79df2b727f57d': ('ACCEPT_RECOMMENDED', 'Electronic airport sign; no paper apparent.'),
    '55b7a4a581331b4b': ('ACCEPT_RECOMMENDED', 'Physical YIELD road sign; no paper apparent.'),
    'cc0626b08c279b2e': ('ACCEPT_RECOMMENDED', 'Physical triangular railway sign; no paper apparent.'),
    '5fc1b05213e13e19': ('UNCERTAIN', 'Physical STOP sign lies on ground; wall-sign condition needs adjudication.'),
    '5563f792d702bdbd': ('ACCEPT_RECOMMENDED', 'Printed cardboard food box; no separate paper document.'),
    '3ba1c115542c0e4d': ('UNCERTAIN', 'Stacked shipping boxes; possible paper in wastebasket at lower left.'),
    '0957f5ff3cb3a2bb': ('ACCEPT_RECOMMENDED', 'Physical STOP street sign; no paper apparent.'),
    '2734da9934561133': ('EXCLUDE_RECOMMENDED', 'Pizza vending machine, not a wall sign.'),
    'b678974e5e218d08': ('EXCLUDE_RECOMMENDED', 'Instant photo print, not a framed rectangle condition.'),
    '2205d48948394a7c': ('ACCEPT_RECOMMENDED', 'Framed portrait; no text document apparent.'),
    '32de943e506f5f39': ('EXCLUDE_RECOMMENDED', 'Papers visible on shelf and floor around pool table.'),
    'eb7a4e24fcc4e6c7': ('ACCEPT_RECOMMENDED', 'Wooden desk outdoors; no paper apparent.'),
    'e1b19352e4432f9e': ('ACCEPT_RECOMMENDED', 'Physical STOP sign in open landscape; no paper apparent.'),
    'a74457d42675c2a7': ('EXCLUDE_RECOMMENDED', 'Many printed paper documents are attached to wall.'),
    'e3d9a16b0b22bb6f': ('EXCLUDE_RECOMMENDED', 'Loose printed sheets are on the desk beside screen.'),
    'fef817805b4d939b': ('EXCLUDE_RECOMMENDED', 'Printed shipping label on carton is a physical paper label.'),
    'fd21435721d28b95': ('ACCEPT_RECOMMENDED', 'Wooden storage box; no separate paper document apparent.'),
    '90b47d8bd8188416': ('ACCEPT_RECOMMENDED', 'Framed embroidered artwork; no paper document apparent.'),
    '08d25117a9cc0d10': ('EXCLUDE_RECOMMENDED', 'Handheld game console; framed-rectangle category is wrong.'),
    '11124dd4875ecf8d': ('EXCLUDE_RECOMMENDED', 'Electronic event screen; wall-sign category is wrong.'),
    '28cddcc95e9926eb': ('EXCLUDE_RECOMMENDED', 'Four physical books are displayed; target-like paper objects.'),
    '43040be867118184': ('UNCERTAIN', 'Game board on table; confirm table-surface condition and no paper.'),
    'fcfbd8e754fea64f': ('UNCERTAIN', 'Kitchen countertop; possible posted paper on refrigerator.'),
    '7408fef212a5d3bc': ('ACCEPT_RECOMMENDED', 'Laptop and monitor screens; no physical paper apparent.'),
    '7a18cc3a0bb314fe': ('ACCEPT_RECOMMENDED', 'Empty archive boxes; no loose paper apparent.'),
    '07d2a7e5d98e6f27': ('EXCLUDE_RECOMMENDED', 'Loose printed card lies on table by gas mask and box.'),
    '0998d865cd16ccec': ('ACCEPT_RECOMMENDED', 'Framed gallery painting; no target paper apparent.'),
    '4f45af2129579818': ('ACCEPT_RECOMMENDED', 'Physical STOP sign; no paper apparent.'),
    '6ece201faba50cfb': ('ACCEPT_RECOMMENDED', 'Storefront illuminated signs; no separate paper apparent.'),
    'f515f74f27c71d34': ('EXCLUDE_RECOMMENDED', 'Meeting participants have physical sheets on tables.'),
    'b6f936a9d0e140b8': ('EXCLUDE_RECOMMENDED', 'Lego object on plain background; table condition is wrong.'),
    '1725834493d5b0e3': ('ACCEPT_RECOMMENDED', 'Person holds a tablet screen; no physical paper apparent.'),
    'c20c9356c83010d3': ('EXCLUDE_RECOMMENDED', 'Illustration of boxes, not a real-world box photograph.'),
    '977c739538c46d64': ('ACCEPT_RECOMMENDED', 'Physical Lego storage box; no paper apparent.'),
    '036525aad0e681b7': ('EXCLUDE_RECOMMENDED', 'Framed newspaper or printed text clippings visible at bottom.'),
    '251f40f36b559ba8': ('ACCEPT_RECOMMENDED', 'Ornate physical frame; no paper document apparent.'),
    '2476bfd11397eaef': ('ACCEPT_RECOMMENDED', 'Physical STOP road sign; no paper apparent.'),
    'cd2f0a3e2c35714e': ('ACCEPT_RECOMMENDED', 'Physical road signs; no paper apparent.'),
    'db22782b8dba34ef': ('EXCLUDE_RECOMMENDED', 'Wooden chest; table-surface condition is wrong.'),
    'cd80ab0918e61d9c': ('ACCEPT_RECOMMENDED', 'Outdoor blue table and chairs; no paper apparent.'),
    '05d4a1a8d2d10d3d': ('ACCEPT_RECOMMENDED', 'Physical road signs; no paper apparent.'),
    '01d3fdb0f6383edb': ('ACCEPT_RECOMMENDED', 'Physical fire-hydrant road sign; no paper apparent.'),
    '66ef4a8a4a84b9b3': ('EXCLUDE_RECOMMENDED', 'Participants hold notebooks or paper near table.'),
    '4e8a3deb19536f31': ('EXCLUDE_RECOMMENDED', 'Numerous loose sheets and printed papers in office.'),
    '2ebea253f54ba55f': ('ACCEPT_RECOMMENDED', 'Kitchen table with flowers; no paper apparent.'),
    '141d8961e111ead7': ('EXCLUDE_RECOMMENDED', 'Participants write on paper or notebooks around table.'),
    'e456b97c9d61ff57': ('EXCLUDE_RECOMMENDED', 'Several loose sheets and book-like items on office desks.'),
    'f2eb62a6a771a095': ('EXCLUDE_RECOMMENDED', 'Computer-rendered game scene, not a real-world photograph.'),
    '1347925c9c5e401d': ('ACCEPT_RECOMMENDED', 'Bar counter and tables; no target paper document apparent.'),
    '73c4177f9fa2af3c': ('ACCEPT_RECOMMENDED', 'Small painted wooden tables and stools; no target paper apparent.'),
}

ENGLISH_RESERVE = {
    'mendeley_207': 'English mining-conference poster; confirm it is a planar paper sheet and check publisher corners.',
    'mendeley_712': 'Card with English phrase design by korea; scope as document and physical group need adjudication.',
    'mendeley_593': 'English IELTS book cover; book is outside single-sheet paper target unless protocol explicitly includes it.',
    'mendeley_673': 'English book back cover; book is outside single-sheet paper target.',
}
RESERVE_OTHER = {
    'mendeley_536': 'Geometry diagram page with little readable language; English scope uncertain.',
    'mendeley_720': 'Similar design-by-korea card to 712; possible same physical document group.',
    'mendeley_10': 'Illustrated page; language not established from contact sheet.',
    'mendeley_882': 'Small red leaflet; language needs original-resolution check.',
    'mendeley_1067': 'Bilingual English/Persian flyer; English predominance and physical group uncertain.',
}


def main() -> None:
    rows = []
    candidates = read_candidates(ROOT)
    primary_negative = [row for row in candidates if row['_source_key'] == 'openimages'
                        and row['candidate_role'] == 'primary']
    assert len(primary_negative) == 50
    assert {row['source_image_id'] for row in primary_negative} == set(OBS)
    for index, row in enumerate(primary_negative):
        suffix = row['source_image_id']
        status = ('EXCLUDE_RECOMMENDED' if suffix in EXCLUDE else
                  'UNCERTAIN' if suffix in UNCERTAIN else 'ACCEPT_RECOMMENDED')
        rows.append({
            'batch_id': f'NEG-{index // 10 + 1:02d}', 'image_id': row['image_id'],
            'candidate_role': 'primary', 'source': 'Open Images V7',
            'proposed_split': row['proposed_split'], 'category': row['category'],
            'ai_recommendation': status, 'ai_observation': OBS[suffix],
            'annotation_concern': 'No corner annotation; inspect entire image for target paper.',
            'uncertainty_reason': OBS[suffix] if status != 'ACCEPT_RECOMMENDED' else '',
            'inspection_method': 'AI opened the individual original JPEG file',
            'source_group_proposal': row.get('author_profile_url', ''),
            'license_url': row['license_url'], 'image_sha256': row['sha256'],
            'human_confirmed': '0',
        })
    negative_reserves = [row for row in candidates if row['_source_key'] == 'openimages'
                         and row['candidate_role'] == 'reserve']
    for index, row in enumerate(negative_reserves):
        suffix = row['source_image_id']
        assessed = suffix in OI_RESERVE
        status, observation = OI_RESERVE.get(
            suffix, ('UNCERTAIN', 'New reserve: full-resolution image inspection pending.'))
        rows.append({
            'batch_id': f'NEG-R{index // 10 + 1:02d}', 'image_id': row['image_id'],
            'candidate_role': 'reserve', 'source': 'Open Images V7',
            'proposed_split': row['proposed_split'], 'category': row['category'],
            'ai_recommendation': status, 'ai_observation': observation,
            'annotation_concern': 'No corner annotation; inspect entire image for target paper.',
            'uncertainty_reason': observation if status != 'ACCEPT_RECOMMENDED' else '',
            'inspection_method': ('AI opened individual original JPEG' if assessed else
                                  'Original-resolution inspection pending'),
            'source_group_proposal': row.get('author_profile_url', ''),
            'license_url': row['license_url'], 'image_sha256': row['sha256'],
            'human_confirmed': '0',
        })
    with (ROOT / 'acquisition/ai_primary_recommendations.csv').open(
            encoding='utf-8', newline='') as handle:
        old_recommendations = {row['image_id']: row for row in csv.DictReader(handle)}
    primary_positive = [row for row in candidates if row['_source_key'] == 'mendeley'
                        and row['candidate_role'] == 'primary']
    assert len(primary_positive) == 40
    for index, row in enumerate(primary_positive):
        earlier = old_recommendations[row['image_id']]
        old_status = earlier['proposed_decision']
        language_only = ('outside English-document scope' in earlier['reason'] or
                         'English scope' in earlier['reason'])
        new_status = 'REASSESS_MULTILINGUAL' if language_only else old_status
        rows.append({
            'batch_id': f'POS-{index // 10 + 1:02d}', 'image_id': row['image_id'],
            'candidate_role': 'primary', 'source': 'Mendeley corner localization v3',
            'proposed_split': row['proposed_split'], 'category': row['category'],
            'ai_recommendation': new_status,
            'ai_observation': earlier['reason'] + (' Language alone no longer excludes this candidate.'
                                                   if language_only else ''),
            'annotation_concern': earlier['annotation_assessment'],
            'uncertainty_reason': (earlier['reason'] if new_status in
                                   {'HUMAN_CONFIRMATION_REQUIRED', 'REASSESS_MULTILINGUAL'} else ''),
            'inspection_method': earlier['verification_method'],
            'source_group_proposal': 'PHYSICAL_DOCUMENT_GROUP_PENDING',
            'license_url': row['license_url'], 'image_sha256': row['sha256'],
            'human_confirmed': '0',
        })
    reserves = [row for row in candidates if row['_source_key'] == 'mendeley'
                and row['candidate_role'] == 'reserve']
    assert len(reserves) == 34
    for index, row in enumerate(reserves):
        image_id = row['image_id']
        if image_id in ENGLISH_RESERVE:
            status, observation = 'UNCERTAIN', ENGLISH_RESERVE[image_id]
        elif image_id in RESERVE_OTHER:
            status, observation = 'UNCERTAIN', RESERVE_OTHER[image_id]
        else:
            status = 'REASSESS_MULTILINGUAL'
            observation = ('Contact sheet showed non-English text or uncertain object type. '
                           'Check original image for planar physical paper and valid corners.')
        rows.append({
            'batch_id': f'POS-R{index // 10 + 1:02d}', 'image_id': image_id,
            'candidate_role': 'reserve', 'source': 'Mendeley corner localization v3',
            'proposed_split': row['proposed_split'], 'category': row['category'],
            'ai_recommendation': status, 'ai_observation': observation,
            'annotation_concern': 'Publisher quadrilateral overlaid; individual corner check still required.',
            'uncertainty_reason': observation if status in {'UNCERTAIN', 'REASSESS_MULTILINGUAL'} else '',
            'inspection_method': ('AI opened individual original JPEG' if image_id in ENGLISH_RESERVE else
                                  'AI inspected reserve contact sheet; original-resolution review pending'),
            'source_group_proposal': 'PHYSICAL_DOCUMENT_GROUP_PENDING',
            'license_url': row['license_url'], 'image_sha256': row['sha256'],
            'human_confirmed': '0',
        })
    historical_exclusions = [row for row in candidates if row['_source_key'] == 'mendeley'
                             and row['candidate_role'] == 'excluded_visual_triage']
    for row in historical_exclusions:
        rows.append({
            'batch_id': 'POS-X01', 'image_id': row['image_id'],
            'candidate_role': row['candidate_role'], 'source': 'Mendeley corner localization v3',
            'proposed_split': row['proposed_split'], 'category': row['category'],
            'ai_recommendation': 'MULTILINGUAL_REASSESSMENT_REQUIRED',
            'ai_observation': 'Earlier English-only exclusion; Persian text is visible, but physical paper eligibility must be rechecked.',
            'annotation_concern': 'Publisher quadrilateral requires individual original-image check.',
            'uncertainty_reason': 'Language is non-English; new multilingual geometry protocol permits it if planar paper and corners are sound.',
            'inspection_method': 'Earlier visual triage; new human review pending',
            'source_group_proposal': 'PHYSICAL_DOCUMENT_GROUP_PENDING',
            'license_url': row['license_url'], 'image_sha256': row['sha256'],
            'human_confirmed': '0',
        })
    output = ROOT / 'acquisition/ai_recovery_recommendations.csv'
    with output.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(dict(Counter((row['source'], row['ai_recommendation']) for row in rows)))


if __name__ == '__main__':
    main()
