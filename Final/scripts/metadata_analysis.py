"""
Metadata Analysis for Difficulty Regressor Feature Extraction

This script analyzes the entity metadata available in the TimebankNT dataset
to inform feature extraction design for the difficulty regressor.

Task 1 of add-difficulty-regressor openspec change.
"""

import sys
sys.path.insert(0, 'src')

from collections import Counter
from tre.utils.data_utils import load_dataset

# ============================================================
# 1. Load Dataset
# ============================================================
DATASET_PATH = "data/_deprecated/timebankNT_start_point_docs_cleaned_2.pkl"

print("=" * 70)
print("METADATA ANALYSIS FOR DIFFICULTY REGRESSOR")
print("=" * 70)

docs = load_dataset(path=DATASET_PATH)
print(f"\nDataset loaded: {len(docs)} documents")

# Convert to list if dict
if isinstance(docs, dict):
    doc_list = list(docs.values())
else:
    doc_list = list(docs)

# ============================================================
# 2. Analyze Event Object Fields
# ============================================================
print("\n" + "=" * 70)
print("2. EVENT OBJECT FIELDS")
print("=" * 70)

sample_doc = doc_list[0]
sample_event = list(sample_doc.events)[0]

print(f"\nEvent type: {type(sample_event)}")
print("\nAvailable attributes (non-callable):")
for attr in sorted(dir(sample_event)):
    if not attr.startswith('_'):
        try:
            val = getattr(sample_event, attr)
            if not callable(val):
                print(f"  {attr}: {repr(val)[:80]}")
        except Exception as e:
            print(f"  {attr}: <error: {e}>")

print("\n--- Sample Events from First Document ---")
for i, event in enumerate(list(sample_doc.events)[:5]):
    print(f"\nEvent {i+1}:")
    print(f"  id:       {event.id}")
    print(f"  text:     {event.text}")
    print(f"  offsets:  {event.offsets}")
    print(f"  class_:   {event.class_}")
    print(f"  tense:    {event.tense}")
    print(f"  pos:      {event.pos}")
    print(f"  nt_type:  {getattr(event, 'nt_type', 'N/A')}")
    print(f"  instances: {len(event.instances)} instances")
    for j, inst in enumerate(event.instances[:2]):
        print(f"    Instance {j+1}: eiid={inst.eiid}, tense={inst.tense}, aspect={inst.aspect}, polarity={inst.polarity}, pos={inst.pos}, modality={inst.modality}")

# ============================================================
# 3. Analyze Timex Object Fields
# ============================================================
print("\n" + "=" * 70)
print("3. TIMEX OBJECT FIELDS")
print("=" * 70)

sample_timex = list(sample_doc.timexs)[0]

print(f"\nTimex type: {type(sample_timex)}")
print("\nAvailable attributes (non-callable):")
for attr in sorted(dir(sample_timex)):
    if not attr.startswith('_'):
        try:
            val = getattr(sample_timex, attr)
            if not callable(val):
                print(f"  {attr}: {repr(val)[:80]}")
        except Exception as e:
            print(f"  {attr}: <error: {e}>")

print("\n--- Sample Timexs from First Document ---")
for i, timex in enumerate(list(sample_doc.timexs)[:5]):
    print(f"\nTimex {i+1}:")
    print(f"  id:         {timex.id}")
    print(f"  text:       {timex.text}")
    print(f"  offsets:    {timex.offsets}")
    print(f"  timex_type: {getattr(timex, 'timex_type', 'N/A')}")
    print(f"  value:      {timex.value}")
    print(f"  is_dct:     {timex.is_dct}")

# ============================================================
# 4. Analyze EventInstance Object Fields
# ============================================================
print("\n" + "=" * 70)
print("4. EVENTINSTANCE OBJECT FIELDS")
print("=" * 70)

# Find an event with instances
sample_instance = None
for event in sample_doc.events:
    if event.instances:
        sample_instance = event.instances[0]
        break

if sample_instance:
    print(f"\nEventInstance type: {type(sample_instance)}")
    print("\nAvailable attributes (non-callable):")
    for attr in sorted(dir(sample_instance)):
        if not attr.startswith('_'):
            try:
                val = getattr(sample_instance, attr)
                if not callable(val):
                    # Don't print the event object fully to avoid recursion
                    if attr == 'event':
                        print(f"  event: Event(id={val.id}, text={val.text})")
                    else:
                        print(f"  {attr}: {repr(val)[:80]}")
            except Exception as e:
                print(f"  {attr}: <error: {e}>")
else:
    print("\nNo EventInstance found in sample document")

# ============================================================
# 5. Examine Document Metadata
# ============================================================
print("\n" + "=" * 70)
print("5. DOCUMENT METADATA")
print("=" * 70)

print(f"\nDocument type: {type(sample_doc)}")
print("\nDocument-level attributes:")
print(f"  name:               {sample_doc.name}")
print(f"  start_point:        {sample_doc.start_point}")
print(f"  isolation_threshold: {sample_doc.isolation_threshold}")
print(f"  num_entities:       {len(sample_doc.entities)}")
print(f"  num_events:         {len(sample_doc.events)}")
print(f"  num_timexs:         {len(sample_doc.timexs)}")
print(f"  num_signals:        {len(sample_doc.signals)}")
print(f"  num_tlinks:         {len(sample_doc.tlinks)}")
print(f"  dct:                {sample_doc.dct}")

print(f"\n  isolated_entities:  {len(sample_doc.isolated_entities)} entities")
if sample_doc.isolated_entities:
    for i, ent in enumerate(sample_doc.isolated_entities[:3]):
        print(f"    {i+1}. {ent.format_str()} (type: {type(ent).__name__})")

nt_annot = getattr(sample_doc, 'nt_annotations', {})
print(f"\n  nt_annotations:     {len(nt_annot)} annotations")
if nt_annot:
    for i, (eid, ann) in enumerate(list(nt_annot.items())[:3]):
        print(f"    {eid}: {ann}")

print(f"\n  signals (sample):   {len(sample_doc.signals)} signals")
if sample_doc.signals:
    for i, sig in enumerate(list(sample_doc.signals)[:5]):
        print(f"    {i+1}. {sig.id}: '{sig.text}' at {sig.offsets}")

# ============================================================
# 6. Catalog Unique Values for Categorical Fields
# ============================================================
print("\n" + "=" * 70)
print("6. UNIQUE VALUES FOR CATEGORICAL FIELDS")
print("=" * 70)

# Collect all values across all documents
event_class_values = Counter()
event_tense_values = Counter()
event_pos_values = Counter()
event_nt_type_values = Counter()

instance_tense_values = Counter()
instance_aspect_values = Counter()
instance_polarity_values = Counter()
instance_pos_values = Counter()
instance_modality_values = Counter()

timex_type_values = Counter()
timex_is_dct_values = Counter()

for doc in doc_list:
    for event in doc.events:
        event_class_values[event.class_] += 1
        event_tense_values[event.tense] += 1
        event_pos_values[event.pos] += 1
        event_nt_type_values[getattr(event, 'nt_type', None)] += 1

        for inst in event.instances:
            instance_tense_values[inst.tense] += 1
            instance_aspect_values[inst.aspect] += 1
            instance_polarity_values[inst.polarity] += 1
            instance_pos_values[inst.pos] += 1
            instance_modality_values[inst.modality] += 1

    for timex in doc.timexs:
        timex_type_values[getattr(timex, 'timex_type', None)] += 1
        timex_is_dct_values[timex.is_dct] += 1

print("\n--- Event Fields ---")
print(f"\nclass_ values ({len(event_class_values)} unique):")
for val, count in event_class_values.most_common():
    print(f"  {val}: {count}")

print(f"\ntense values ({len(event_tense_values)} unique):")
for val, count in event_tense_values.most_common():
    print(f"  {val}: {count}")

print(f"\npos values ({len(event_pos_values)} unique):")
for val, count in event_pos_values.most_common():
    print(f"  {val}: {count}")

print(f"\nnt_type values ({len(event_nt_type_values)} unique):")
for val, count in event_nt_type_values.most_common():
    print(f"  {val}: {count}")

print("\n--- EventInstance Fields ---")
print(f"\ninstance tense values ({len(instance_tense_values)} unique):")
for val, count in instance_tense_values.most_common():
    print(f"  {val}: {count}")

print(f"\ninstance aspect values ({len(instance_aspect_values)} unique):")
for val, count in instance_aspect_values.most_common():
    print(f"  {val}: {count}")

print(f"\ninstance polarity values ({len(instance_polarity_values)} unique):")
for val, count in instance_polarity_values.most_common():
    print(f"  {val}: {count}")

print(f"\ninstance pos values ({len(instance_pos_values)} unique):")
for val, count in instance_pos_values.most_common():
    print(f"  {val}: {count}")

print(f"\ninstance modality values ({len(instance_modality_values)} unique):")
for val, count in instance_modality_values.most_common():
    print(f"  {val}: {count}")

print("\n--- Timex Fields ---")
print(f"\ntimex_type values ({len(timex_type_values)} unique):")
for val, count in timex_type_values.most_common():
    print(f"  {val}: {count}")

print(f"\nis_dct values ({len(timex_is_dct_values)} unique):")
for val, count in timex_is_dct_values.most_common():
    print(f"  {val}: {count}")

# ============================================================
# 7. Summary Statistics
# ============================================================
print("\n" + "=" * 70)
print("7. SUMMARY STATISTICS")
print("=" * 70)

total_events = sum(len(doc.events) for doc in doc_list)
total_timexs = sum(len(doc.timexs) for doc in doc_list)
total_signals = sum(len(doc.signals) for doc in doc_list)
total_tlinks = sum(len(doc.tlinks) for doc in doc_list)
total_instances = sum(len(inst) for doc in doc_list for event in doc.events for inst in [event.instances])

print(f"\nTotal across all {len(doc_list)} documents:")
print(f"  Events:          {total_events}")
print(f"  Timexs:          {total_timexs}")
print(f"  Signals:         {total_signals}")
print(f"  TLinks:          {total_tlinks}")
print(f"  EventInstances:  {total_instances}")

# Check for nt_annotations
docs_with_nt = sum(1 for doc in doc_list if getattr(doc, 'nt_annotations', None))
print(f"\n  Documents with NT annotations: {docs_with_nt}/{len(doc_list)}")

# Check for isolated entities
docs_with_isolated = sum(1 for doc in doc_list if doc.isolated_entities)
total_isolated = sum(len(doc.isolated_entities) for doc in doc_list)
print(f"  Documents with isolated entities: {docs_with_isolated}/{len(doc_list)}")
print(f"  Total isolated entities: {total_isolated}")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
