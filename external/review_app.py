"""Human review UI for frozen external candidate selection."""
from __future__ import annotations

import base64
import csv
import html
import json
import sys
from collections import Counter
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.external_review_store import (  # noqa: E402
    EXCLUSION_REASONS, NEGATIVE_CATEGORIES, POSITIVE_CATEGORIES,
    ROOT, progress, read_candidates, read_reviews, save_decision, validate_decision,
)


def overlay(image_path: Path, width: int, height: int, encoded: str) -> None:
    if not encoded:
        return
    try:
        points = json.loads(encoded)
        polygon = ' '.join(f'{float(x)},{float(y)}' for x, y in points)
    except (ValueError, TypeError):
        st.warning('Corner JSON cannot be drawn. Correct the coordinates before accepting.')
        return
    data = base64.b64encode(image_path.read_bytes()).decode('ascii')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           'style="width:100%;height:auto">'
           f'<image href="data:image/jpeg;base64,{data}" width="{width}" height="{height}"/>'
           f'<polygon points="{html.escape(polygon)}" fill="none" stroke="#ff3030" '
           f'stroke-width="{max(width, height) / 300:.1f}"/>'
           '</svg>')
    components.html(svg, height=600, scrolling=True)


def queue_rows(candidates: list[dict], reviews: dict, queue: str, source: str,
               split: str, category: str, confirmation: dict | None = None) -> list[dict]:
    def status(row: dict) -> str:
        return reviews.get(row['image_id'], {}).get('status', 'pending')

    result = []
    confirmation = confirmation or {}
    for row in candidates:
        role = row['candidate_role']
        proposed_role = confirmation.get(row['image_id'], {}).get('queue_role')
        if queue == 'Shortlist pending' and (proposed_role != 'primary' or status(row) != 'pending'):
            continue
        if queue == 'Shortlist all' and proposed_role != 'primary':
            continue
        if queue == 'Replacement reserves' and (proposed_role != 'reserve' or status(row) != 'pending'):
            continue
        if queue == 'Primary pending' and (role != 'primary' or status(row) != 'pending'):
            continue
        if queue == 'Primary all' and role != 'primary':
            continue
        if queue == 'Reserve pending' and (role != 'reserve' or status(row) != 'pending'):
            continue
        if queue == 'Reserve all' and role != 'reserve':
            continue
        if queue == 'Preliminary exclusions' and role != 'excluded_visual_triage':
            continue
        if source != 'All' and row['_source_key'] != source:
            continue
        if split != 'All' and row['proposed_split'] != split:
            continue
        if (category != 'All' and row['category'] != category and
                confirmation.get(row['image_id'], {}).get('proposed_condition') != category):
            continue
        result.append(row)
    priority = {'primary': 0, 'reserve': 1, 'excluded_visual_triage': 2}
    if queue.startswith('Shortlist') or queue == 'Replacement reserves':
        queue_order = {image_id: index for index, image_id in enumerate(confirmation)}
        return sorted(result, key=lambda row: queue_order.get(row['image_id'], len(queue_order)))
    return sorted(result, key=lambda row: (priority.get(row['candidate_role'], 3),
                                           row['_source_key'], row['_selection_order']))


def batch_review(rows: list[dict], reviews: dict, recommendations: dict,
                 reviewer: str, confirmation: dict | None = None) -> None:
    """Save only explicitly checked rows from one visible AI batch."""
    st.caption('Review each original image. AI-prefilled decisions remain unconfirmed until '
               'you check that image and submit this batch.')
    staged = []
    confirmation = confirmation or {}
    with st.form('batch_review_form'):
        for row in rows[:15]:
            image_id = row['image_id']
            old = reviews.get(image_id, {})
            ai = recommendations.get(image_id, {})
            proposed = confirmation.get(image_id, {})
            st.markdown(f'#### {image_id} · {row["proposed_split"]} · {row["category"]}')
            st.image(str(ROOT / row['image_path']), width=550)
            if row.get('corners'):
                st.caption('Publisher corner overlay (proposal; verify against original):')
                overlay(ROOT / row['image_path'], int(row['width']), int(row['height']),
                        row['corners'])
            st.caption(f'License: {row.get("license_url", "")} · Source: '
                       f'{row.get("original_landing_url", "")}')
            st.info(f"AI only: {ai.get('ai_recommendation', 'none')} · "
                    f"{ai.get('ai_observation', '')}")
            if proposed:
                st.caption(f"Proposed condition: {proposed.get('proposed_condition', '')} | "
                           f"Language/script: {proposed.get('proposed_language_script', '')} | "
                           f"Source group: {proposed.get('proposed_source_group', '') or 'unresolved'}")
                st.caption(proposed.get('source_group_basis', ''))
                if proposed.get('annotation_concern') or proposed.get('possible_related_photo_ids'):
                    st.warning(f"Review concern: {proposed.get('annotation_concern', '')} "
                               f"Related photos: {proposed.get('possible_related_photo_ids', '')}")
            default = ('Accept' if old.get('status') == 'accepted' else
                       'Exclude' if old.get('status') == 'excluded' else
                       'Accept' if ai.get('ai_recommendation') == 'ACCEPT_RECOMMENDED' else
                       'Exclude' if ai.get('ai_recommendation') == 'EXCLUDE_RECOMMENDED' else 'Choose')
            choice = st.selectbox(f'{image_id} decision', ('Choose', 'Accept', 'Exclude'),
                                  index=('Choose', 'Accept', 'Exclude').index(default),
                                  key=f'b_decision_{image_id}')
            label = row['proposed_label']
            allowed = POSITIVE_CATEGORIES if label == 'document' else NEGATIVE_CATEGORIES
            category = st.selectbox(f'{image_id} condition', ('Choose',) + allowed,
                                    index=(('Choose',) + allowed).index(
                                        old.get('category', proposed.get('proposed_condition', row['category'])))
                                    if old.get('category', proposed.get('proposed_condition', row['category'])) in allowed else 0,
                                    key=f'b_category_{image_id}')
            language = st.text_input(f'{image_id} actual language/script',
                                     value=old.get('language_script', proposed.get('proposed_language_script', '')),
                                     disabled=label != 'document', key=f'b_language_{image_id}')
            language_checked = st.checkbox(f'{image_id} language/script checked',
                                           value=bool(old.get('language_reviewed', False)),
                                           disabled=label != 'document', key=f'b_language_check_{image_id}')
            english = st.checkbox(f'{image_id} English subgroup confirmed',
                                  value=bool(old.get('verified_english', False)),
                                  disabled=label != 'document', key=f'b_english_{image_id}')
            corners = st.text_area(f'{image_id} TL/TR/BR/BL original-pixel corners',
                                   value=json.dumps(old['corners']) if old.get('corners')
                                   else row.get('corners', ''),
                                   disabled=label != 'document', key=f'b_corners_{image_id}')
            corners_checked = st.checkbox(f'{image_id} four corners visually checked',
                                          value=bool(old.get('corner_verified', False)),
                                          disabled=label != 'document', key=f'b_corners_check_{image_id}')
            whole_checked = st.checkbox(f'{image_id} entire scene has no target paper',
                                        value=bool(old.get('whole_image_negative_checked', False)),
                                        disabled=label != 'non_document', key=f'b_whole_{image_id}')
            scene = st.text_input(f'{image_id} physical scene ID',
                                  value=old.get('scene_id', row.get('scene_id', '')),
                                  key=f'b_scene_{image_id}')
            obj = st.text_input(f'{image_id} physical object/document ID',
                                value=old.get('object_id', row.get('object_id', '')),
                                key=f'b_object_{image_id}')
            group = st.text_input(f'{image_id} physical source group ID',
                                  value=old.get('source_group_id', proposed.get('proposed_source_group', '') or
                                                row.get('source_group_id', '') or
                                                row.get('author_profile_url', '')),
                                  key=f'b_group_{image_id}')
            reason = st.selectbox(f'{image_id} exclusion reason', ('Choose reason',) + EXCLUSION_REASONS,
                                  index=(('Choose reason',) + EXCLUSION_REASONS).index(
                                      old.get('exclusion_reason', 'Choose reason'))
                                  if old.get('exclusion_reason') in EXCLUSION_REASONS else 0,
                                  disabled=choice != 'Exclude', key=f'b_reason_{image_id}')
            note = st.text_area(f'{image_id} review note',
                                value=old.get('note', f"AI observation to confirm: {ai.get('ai_observation', '')}. "
                                                     f"Concern: {proposed.get('annotation_concern', '')}"),
                                key=f'b_note_{image_id}')
            group_checked = st.checkbox(f'{image_id} physical grouping checked',
                                        key=f'b_group_check_{image_id}')
            visual_checked = st.checkbox(f'{image_id} I inspected the original full image',
                                         key=f'b_visual_check_{image_id}')
            staged.append((row, choice, {
                'status': 'accepted' if choice == 'Accept' else 'excluded',
                'label': label, 'category': category, 'reviewer': reviewer,
                'language_script': language, 'language_reviewed': language_checked,
                'verified_english': english, 'corner_verified': corners_checked,
                'whole_image_negative_checked': whole_checked,
                'corners': corners if label == 'document' else '',
                'scene_id': scene, 'object_id': obj, 'source_group_id': group,
                'exclusion_reason': reason if choice == 'Exclude' else '',
                'note': note, 'visual_check': visual_checked,
                'group_checked': group_checked,
            }))
        submitted = st.form_submit_button('Confirm checked images in this batch')
    if submitted:
        try:
            selected = [(row, decision) for row, choice, decision in staged if choice != 'Choose']
            if not selected:
                raise ValueError('Choose at least one reviewed image')
            for row, decision in selected:
                if decision['category'] == 'Choose':
                    if decision['status'] == 'accepted':
                        raise ValueError(f"{row['image_id']}: choose a confirmed condition")
                    decision['category'] = row['category']
                if not decision.pop('group_checked'):
                    raise ValueError(f"{row['image_id']}: confirm physical grouping")
                validate_decision(row, decision, ROOT)
            for row, decision in selected:
                save_decision(row, decision, ROOT)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.success(f'Saved {len(selected)} individually checked decisions')
            st.rerun()


def main() -> None:
    st.set_page_config(page_title='CO3057 external review', layout='wide')
    st.title('CO3057 external dataset review')
    st.caption('Human decisions are saved separately from acquisition CSVs. No scanner predictions are shown.')
    candidates = read_candidates(ROOT)
    reviews = read_reviews(ROOT)
    recommendation_path = ROOT / 'acquisition/ai_recovery_recommendations.csv'
    if recommendation_path.exists():
        with recommendation_path.open(encoding='utf-8', newline='') as handle:
            recommendations = {row['image_id']: row for row in csv.DictReader(handle)}
    else:
        recommendations = {}
    confirmation_path = ROOT / 'acquisition/confirmation_queue.csv'
    if confirmation_path.exists():
        with confirmation_path.open(encoding='utf-8', newline='') as handle:
            confirmation = {row['image_id']: row for row in csv.DictReader(handle)}
        for image_id, proposal in confirmation.items():
            recommendations[image_id] = {
                **recommendations.get(image_id, {}),
                'ai_recommendation': proposal['ai_recommendation'],
                'ai_observation': proposal['ai_observation'],
                'batch_id': proposal['confirmation_batch'],
                'uncertainty_reason': proposal['annotation_concern'],
                'inspection_method': 'AI inspection of individual original and corner overlay',
            }
    else:
        confirmation = {}
    stats = progress(candidates, reviews)
    if 'last_saved' in st.session_state:
        st.success(f"Saved review for {st.session_state.pop('last_saved')}")
    cols = st.columns(4)
    if confirmation:
        proposed_primary = [image_id for image_id, row in confirmation.items()
                            if row['queue_role'] == 'primary']
        proposed_reserve = [image_id for image_id, row in confirmation.items()
                            if row['queue_role'] == 'reserve']
        reviewed_primary = sum(reviews.get(image_id, {}).get('status') in {'accepted', 'excluded'}
                               for image_id in proposed_primary)
        cols[0].metric('Shortlist reviewed', f'{reviewed_primary}/{len(proposed_primary)}')
        cols[1].metric('Shortlist accepted', sum(
            reviews.get(image_id, {}).get('status') == 'accepted' for image_id in proposed_primary))
        cols[2].metric('Shortlist excluded', sum(
            reviews.get(image_id, {}).get('status') == 'excluded' for image_id in proposed_primary))
        cols[3].metric('Replacement reserves', len(proposed_reserve))
        st.progress(reviewed_primary / len(proposed_primary))
    else:
        cols[0].metric('Primary reviewed', f"{stats['primary_accepted'] + stats['primary_excluded']}/{stats['primary_total']}")
        cols[1].metric('Primary accepted', stats['primary_accepted'])
        cols[2].metric('Primary excluded', stats['primary_excluded'])
        cols[3].metric('Reserve reviewed', f"{stats['reserve_accepted'] + stats['reserve_excluded']}/{stats['reserve_total']}")
        if stats['primary_total']:
            st.progress((stats['primary_accepted'] + stats['primary_excluded']) / stats['primary_total'])
    quotas = (('negative_development', 'non_document', 30),
              ('negative_validation', 'non_document', 20),
              ('external_test', 'non_document', 15),
              ('external_test', 'document', 50))
    quota_rows = []
    for split_name, label_name, target in quotas:
        confirmed = sum(reviews.get(row['image_id'], {}).get('status') == 'accepted'
                        for row in candidates if row['proposed_split'] == split_name
                        and row['proposed_label'] == label_name)
        quota_rows.append({'split': split_name, 'label': label_name,
                           'human accepted': confirmed, 'target': target,
                           'remaining': max(0, target - confirmed)})
    st.dataframe(quota_rows, hide_index=True, width='stretch')
    with st.expander('Remaining condition quotas'):
        condition_rows = []
        for split_name, target in (('negative_development', 6),
                                   ('negative_validation', 4), ('external_test', 3)):
            for condition in NEGATIVE_CATEGORIES:
                confirmed = sum(reviews.get(row['image_id'], {}).get('status') == 'accepted'
                                and reviews[row['image_id']].get('category') == condition
                                for row in candidates if row['proposed_split'] == split_name
                                and row['proposed_label'] == 'non_document')
                condition_rows.append({'split': split_name, 'condition': condition,
                                       'confirmed': confirmed, 'target': target,
                                       'remaining': max(0, target - confirmed)})
        for condition, target in zip(POSITIVE_CATEGORIES, (15, 10, 10, 10, 5)):
            confirmed = sum(reviews.get(row['image_id'], {}).get('status') == 'accepted'
                            and reviews[row['image_id']].get('category') == condition
                            for row in candidates if row['proposed_split'] == 'external_test'
                            and row['proposed_label'] == 'document')
            condition_rows.append({'split': 'external_test', 'condition': condition,
                                   'confirmed': confirmed, 'target': target,
                                   'remaining': max(0, target - confirmed)})
        st.dataframe(condition_rows, hide_index=True, width='stretch')
    st.info('Review the 115-image shortlist first. AI proposals and publisher annotations require your confirmation. Use replacement reserves only when needed.')

    with st.sidebar:
        reviewer = st.text_input('Reviewer name', help='Required for every saved decision')
        queue_options = (('Shortlist pending', 'Shortlist all', 'Replacement reserves')
                         if confirmation else ()) + ('Primary pending', 'Primary all',
                         'Reserve pending', 'Reserve all', 'Preliminary exclusions', 'All')
        queue = st.selectbox('Queue', queue_options)
        if queue.startswith('Shortlist') or queue == 'Replacement reserves':
            role = 'reserve' if queue == 'Replacement reserves' else 'primary'
            batch_ids = list(dict.fromkeys(row['confirmation_batch'] for row in confirmation.values()
                                           if row['queue_role'] == role))
        else:
            batch_ids = list(dict.fromkeys(row['batch_id'] for image_id, row in recommendations.items()
                                           if image_id not in confirmation and row.get('batch_id')))
        batch = st.selectbox('AI review batch (about 10 images)',
                             tuple(batch_ids) + ('All batches',),
                             index=0 if batch_ids else len(batch_ids))
        batch_mode = st.checkbox('Batch Review Mode', value=False)
        source = st.selectbox('Source', ('All', 'mendeley', 'openimages', 'self'))
        split = st.selectbox('Project split', ('All', 'negative_development',
                                               'negative_validation', 'external_test'))
        category_filter = st.selectbox('Condition', ('All',) + tuple(sorted(
            {row['category'] for row in candidates} |
            {row['proposed_condition'] for row in confirmation.values()
             if row['proposed_condition']})))
        st.caption('Decisions persist in external/acquisition/reviews.json after closing the browser.')
    visible = queue_rows(candidates, reviews, queue, source, split, category_filter,
                         confirmation)
    if batch != 'All batches':
        visible = [row for row in visible if recommendations.get(row['image_id'], {}).get('batch_id') == batch]
        batch_rows = [row for row in candidates
                      if recommendations.get(row['image_id'], {}).get('batch_id') == batch]
        done = sum(reviews.get(row['image_id'], {}).get('status') in {'accepted', 'excluded'}
                   for row in batch_rows)
        st.caption(f'Batch {batch}: {done}/{len(batch_rows)} individual human decisions saved. '
                   'AI recommendations never count as confirmation.')
    if not visible:
        st.info('No candidates in this queue. Adjust filters or continue with reserves if required.')
        return
    if batch_mode:
        batch_review(visible, reviews, recommendations, reviewer, confirmation)
        return
    by_id = {row['image_id']: row for row in visible}
    chosen_id = st.selectbox('Candidate image', list(by_id),
                             format_func=lambda image_id: (
                                 f"{image_id} · {by_id[image_id]['_source_key']} · "
                                 f"{by_id[image_id]['proposed_split']} · {by_id[image_id]['category']}"))
    candidate = by_id[chosen_id]
    existing = reviews.get(chosen_id, {})
    proposed = confirmation.get(chosen_id, {})
    image_path = ROOT / candidate['image_path']
    st.write(f"**Role:** {proposed.get('queue_role', candidate['candidate_role'])}  |  **Proposed label:** "
             f"{candidate['proposed_label']}  |  **Image:** {candidate['width']}×{candidate['height']}")
    st.caption(f"Source: {candidate['source']} · SHA-256: {candidate['sha256']}")
    st.caption(f"License: {candidate.get('license_url', '')} | Original source: "
               f"{candidate.get('original_landing_url', '')}")
    ai = recommendations.get(chosen_id)
    if ai:
        st.info(f"AI recommendation only: {ai['ai_recommendation']} | "
                f"{ai['ai_observation']} | Method: {ai['inspection_method']}")
        if ai['uncertainty_reason']:
            st.warning(f"Review concern: {ai['uncertainty_reason']}")
    if proposed:
        st.caption(f"Proposed condition: {proposed['proposed_condition']} | "
                   f"Language/script: {proposed['proposed_language_script']} | "
                   f"Source group: {proposed['proposed_source_group'] or 'unresolved'}")
        st.caption(proposed['source_group_basis'])
        if proposed['possible_related_photo_ids']:
            st.warning(f"Possibly related photos: {proposed['possible_related_photo_ids']}")
    if candidate['candidate_role'] == 'excluded_visual_triage':
        st.warning('Earlier English-only triage excluded this image. It may be reviewed for multilingual geometry; inspect the original and corners.')
    if existing:
        st.info(f"Saved decision: {existing['status']} · {existing['reviewer']} · {existing['reviewed_at']}")
    left, right = st.columns([3, 2])
    with left:
        st.image(str(image_path), width='stretch')
        st.download_button('Download original-resolution file', image_path.read_bytes(),
                           file_name=image_path.name, mime='image/jpeg')
        if candidate.get('corners') and st.checkbox('Show proposed corner overlay', value=False,
                                                    key=f'overlay_{chosen_id}'):
            overlay(image_path, int(candidate['width']), int(candidate['height']),
                    candidate['corners'])
    with right:
        st.markdown('### Record a decision')
        with st.form(key=f'review_form_{chosen_id}'):
            decision_options = ('Choose', 'Accept', 'Exclude')
            existing_decision = ('Accept' if existing.get('status') == 'accepted'
                                 else 'Exclude' if existing.get('status') == 'excluded'
                                 else 'Accept' if proposed.get('ai_recommendation') == 'ACCEPT_RECOMMENDED'
                                 else 'Choose')
            choice = st.selectbox('Decision', decision_options,
                                  index=decision_options.index(existing_decision))
            label_options = ('document', 'non_document', 'ambiguous')
            default_label = existing.get('label', candidate['proposed_label'])
            label = st.selectbox('Confirmed label', label_options,
                                 index=label_options.index(default_label))
            allowed_categories = (POSITIVE_CATEGORIES if candidate['proposed_label'] == 'document'
                                  else NEGATIVE_CATEGORIES)
            if candidate['_source_key'] == 'self':
                category = st.text_input('Condition category',
                                         value=existing.get('category', candidate['category']))
            else:
                initial_category = existing.get('category',
                                                proposed.get('proposed_condition', candidate['category']))
                options = ('Choose',) + allowed_categories
                category = st.selectbox('Condition category', options,
                                        index=options.index(initial_category)
                                        if initial_category in options else 0)
            language_script = st.text_input('Actual language/script (English, Persian, Turkish, etc.)',
                                             value=existing.get('language_script',
                                                                proposed.get('proposed_language_script', '')),
                                             disabled=label != 'document')
            language_reviewed = st.checkbox('I checked the actual document language/script',
                                             value=bool(existing.get('language_reviewed', False)),
                                             disabled=label != 'document')
            verified_english = st.checkbox('English document subgroup confirmed',
                                            value=bool(existing.get('verified_english', False)),
                                            disabled=label != 'document')
            corner_verified = st.checkbox('Four corners visually checked',
                                           value=bool(existing.get('corner_verified', False)),
                                           disabled=label != 'document')
            corners = st.text_area('Corners: TL, TR, BR, BL in original pixels',
                                   value=json.dumps(existing['corners']) if existing.get('corners')
                                   else candidate.get('corners', ''),
                                   disabled=label != 'document')
            negative_checked = st.checkbox('Entire image checked: no target paper document',
                                            value=bool(existing.get('whole_image_negative_checked', False)),
                                            disabled=label != 'non_document')
            scene_id = st.text_input('Physical scene ID',
                                     value=existing.get('scene_id', candidate.get('scene_id', '')))
            object_id = st.text_input('Physical document/object ID',
                                      value=existing.get('object_id', candidate.get('object_id', '')))
            source_group = st.text_input('Capture/source group ID',
                                         value=existing.get('source_group_id',
                                                            proposed.get('proposed_source_group', '') or
                                                            candidate.get('source_group_id', '') or
                                                            candidate.get('author_profile_url', '') or ''))
            if choice == 'Exclude':
                reason_options = ('Choose reason',) + EXCLUSION_REASONS
                old_reason = existing.get('exclusion_reason', '')
                reason = st.selectbox('Exclusion reason', reason_options,
                                      index=reason_options.index(old_reason)
                                      if old_reason in reason_options else 0)
            else:
                reason = ''
            note = st.text_area('Review note', value=existing.get(
                'note', f"AI observation to confirm: {proposed.get('ai_observation', '')}. "
                        f"Concern: {proposed.get('annotation_concern', '')}"))
            group_checked = st.checkbox('I checked physical scene, object, and source grouping')
            visual_check = st.checkbox('I visually inspected this full-resolution image and annotation')
            submitted = st.form_submit_button('Save review')
        if submitted:
            try:
                if choice == 'Choose':
                    raise ValueError('Choose Accept or Exclude')
                if not group_checked:
                    raise ValueError('Confirm physical scene, object, and source grouping')
                saved = save_decision(candidate, {
                    'status': 'excluded' if choice == 'Exclude' else 'accepted',
                    'label': label, 'category': category, 'reviewer': reviewer,
                    'scene_id': scene_id, 'object_id': object_id,
                    'source_group_id': source_group, 'verified_english': verified_english,
                    'language_script': language_script, 'language_reviewed': language_reviewed,
                    'corner_verified': corner_verified,
                    'whole_image_negative_checked': negative_checked,
                    'corners': corners if label == 'document' else '',
                    'exclusion_reason': reason, 'note': note,
                    'visual_check': visual_check,
                }, ROOT)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state['last_saved'] = saved['image_id']
                st.rerun()
    st.markdown('### Progress by proposed split and condition')
    rows = []
    for (part, condition), count in sorted(Counter(
            (row['proposed_split'], row['category']) for row in candidates
            if row['candidate_role'] == 'primary').items()):
        subset = [row for row in candidates if row['candidate_role'] == 'primary'
                  and row['proposed_split'] == part and row['category'] == condition]
        rows.append({'split': part, 'condition': condition, 'primary_total': count,
                     'accepted': sum(reviews.get(row['image_id'], {}).get('status') == 'accepted'
                                     for row in subset),
                     'excluded': sum(reviews.get(row['image_id'], {}).get('status') == 'excluded'
                                     for row in subset)})
    st.dataframe(rows, hide_index=True, width='stretch')


if __name__ == '__main__':
    main()
