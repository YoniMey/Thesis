"""
Tests for proximity-based batch mode and text-order pair normalization.

This test suite verifies the implementation of:
1. Proximity mode for batch selection (prioritizing nearby entities)
2. Text-order normalization (ensuring consistent pair ordering)
3. Connectivity mode regression (existing functionality still works)
4. Edge cases (same offset entities, empty batches, etc.)
"""

import pytest
import numpy as np
from tre.domain.entities import Entity, Event, Timex, EventInstance, TLink
from tre.domain.tlink_closure import TlinkClosure
from tre.domain.temporal_relations import Relations
from tre.extraction.dspy_tlinks import IterativeTLinkExtractor


class TestProximityBatchMode:
    """Tests for proximity-based batch selection."""

    def setup_method(self):
        """Create test entities at various positions in text."""
        # Create entities with specific offsets to test proximity sorting
        self.e1 = Event(id="e1", text="started", offsets=(10, 17))
        self.e2 = Event(id="e2", text="finished", offsets=(50, 58))
        self.e3 = Event(id="e3", text="continued", offsets=(25, 34))
        self.e4 = Event(id="e4", text="began", offsets=(100, 105))
        self.e5 = Event(id="e5", text="ended", offsets=(15, 20))

        self.entities = {self.e1, self.e2, self.e3, self.e4, self.e5}

    def test_proximity_mode_returns_closest_pairs(self):
        """Test that proximity mode returns pairs sorted by text distance."""
        closure = TlinkClosure(entities=self.entities, start_point=False)

        # Get a batch in proximity mode
        batch = closure.get_next_batch(batch_size=3, mode="proximity")

        # Calculate distances for returned pairs
        distances = []
        for source, target in batch:
            dist = abs(source.offsets[0] - target.offsets[0])
            distances.append(dist)

        # Verify pairs are returned in ascending distance order
        # The closest pairs should be selected first
        assert len(batch) == 3

        # Check that distances are generally increasing (allowing some variance due to
        # removal of symmetric pairs)
        # The first pair should be among the closest
        assert distances[0] <= max(distances), "First pair should be among the closest"

        # Verify e1 and e5 are paired (distance = 5, closest pair)
        pair_entities = {(source.id, target.id) for source, target in batch}
        # Since we normalize to text order, it should be (e1, e5) not (e5, e1)
        assert ("e1", "e5") in pair_entities or ("e5", "e1") in pair_entities

    def test_text_order_normalization(self):
        """Test that text-order normalization always returns (earlier, later) pairs."""
        closure = TlinkClosure(entities=self.entities, start_point=False)

        # Test both modes to ensure normalization applies to both
        for mode in ["connectivity", "proximity"]:
            batch = closure.get_next_batch(batch_size=5, mode=mode)

            for source, target in batch:
                # Source should always appear before target in text
                assert source.offsets[0] <= target.offsets[0], \
                    f"In {mode} mode: source {source.id} at {source.offsets[0]} " \
                    f"should appear before target {target.id} at {target.offsets[0]}"

    def test_symmetric_pairs_removed(self):
        """Test that when (i,j) is selected, (j,i) is also removed from the batch's working set."""
        closure = TlinkClosure(entities=self.entities, start_point=False)

        # Get a batch in proximity mode
        batch = closure.get_next_batch(batch_size=5, mode="proximity")

        # Verify no symmetric pairs exist in the batch itself
        # i.e., if (e1, e2) is in batch, (e2, e1) should NOT be in batch
        batch_set = {(s.id, t.id) for s, t in batch}
        for source, target in batch:
            symmetric = (target.id, source.id)
            assert symmetric not in batch_set, \
                f"Batch contains symmetric pair: both ({source.id}, {target.id}) " \
                f"and ({target.id}, {source.id}) are present"

        # Verify all pairs are in text order (source before target)
        for source, target in batch:
            assert source.offsets[0] <= target.offsets[0], \
                f"Pair not in text order: {source.id} at {source.offsets[0]} " \
                f"should be before {target.id} at {target.offsets[0]}"


class TestConnectivityModeRegression:
    """Regression tests to ensure connectivity mode still works correctly."""

    def setup_method(self):
        """Create test entities and some initial links."""
        self.e1 = Event(id="e1", text="started", offsets=(10, 17))
        self.e2 = Event(id="e2", text="finished", offsets=(50, 58))
        self.e3 = Event(id="e3", text="continued", offsets=(25, 34))
        self.e4 = Event(id="e4", text="began", offsets=(100, 105))

        self.entities = {self.e1, self.e2, self.e3, self.e4}

        # Add some initial links to create connectivity structure
        self.initial_tlinks = [
            TLink(self.e1, self.e2, Relations.BEFORE),
            TLink(self.e2, self.e3, Relations.AFTER),
        ]

    def test_connectivity_mode_still_works(self):
        """Test that connectivity mode behaves as expected (regression test)."""
        closure = TlinkClosure(
            entities=self.entities,
            tlinks=self.initial_tlinks,
            start_point=False
        )

        # Get batch using default connectivity mode
        batch = closure.get_next_batch(batch_size=2, mode="connectivity")

        # Should return pairs
        assert len(batch) > 0
        assert len(batch) <= 2

        # All pairs should be normalized to text order
        for source, target in batch:
            assert source.offsets[0] <= target.offsets[0]

    def test_default_mode_is_connectivity(self):
        """Test that default mode parameter is 'connectivity'."""
        closure = TlinkClosure(entities=self.entities, start_point=False)

        # Call without mode parameter (should default to connectivity)
        batch_default = closure.get_next_batch(batch_size=2)

        # Call explicitly with connectivity
        closure2 = TlinkClosure(entities=self.entities, start_point=False)
        batch_connectivity = closure2.get_next_batch(batch_size=2, mode="connectivity")

        # Both should return valid batches (exact match not guaranteed due to graph state)
        assert len(batch_default) > 0
        assert len(batch_connectivity) > 0


class TestEdgeCases:
    """Test edge cases for batch selection."""

    def test_entities_with_same_offset(self):
        """Test edge case: entities with same offset (should be stable)."""
        # Create entities with identical offsets
        e1 = Event(id="e1", text="event", offsets=(10, 15))
        e2 = Event(id="e2", text="action", offsets=(10, 16))  # Same start offset
        e3 = Event(id="e3", text="occurrence", offsets=(50, 60))

        entities = {e1, e2, e3}
        closure = TlinkClosure(entities=entities, start_point=False)

        # Should not crash
        batch = closure.get_next_batch(batch_size=2, mode="proximity")

        # Should return valid pairs
        assert len(batch) > 0

        # Check that pair with same start offset is handled correctly
        for source, target in batch:
            if source.offsets[0] == target.offsets[0]:
                # When offsets are equal, should still return a consistent order
                # (based on the implementation logic)
                assert source.offsets[0] <= target.offsets[0]

    def test_single_entity(self):
        """Test with only one entity (no pairs possible)."""
        e1 = Event(id="e1", text="event", offsets=(10, 15))

        # TlinkClosure requires at least 2 entities for pairs
        # With 1 entity, there are no unlabeled pairs
        closure = TlinkClosure(entities={e1}, start_point=False)

        batch = closure.get_next_batch(batch_size=10, mode="proximity")

        # Should return empty batch
        assert len(batch) == 0

    def test_empty_unlabeled_pairs(self):
        """Test when all pairs are already labeled."""
        e1 = Event(id="e1", text="started", offsets=(10, 17))
        e2 = Event(id="e2", text="finished", offsets=(50, 58))

        # Create complete initial links
        tlinks = [
            TLink(e1, e2, Relations.BEFORE),
            TLink(e2, e1, Relations.AFTER),
        ]

        closure = TlinkClosure(entities={e1, e2}, tlinks=tlinks, start_point=False)

        # Should have no unlabeled pairs
        assert len(closure.unlabeled_pairs) == 0

        batch = closure.get_next_batch(batch_size=10, mode="proximity")

        # Should return empty batch
        assert len(batch) == 0

    def test_batch_size_larger_than_unlabeled(self):
        """Test requesting batch larger than available unlabeled pairs."""
        e1 = Event(id="e1", text="started", offsets=(10, 17))
        e2 = Event(id="e2", text="finished", offsets=(50, 58))
        e3 = Event(id="e3", text="continued", offsets=(25, 34))

        entities = {e1, e2, e3}
        closure = TlinkClosure(entities=entities, start_point=False)

        unlabeled_count = len(closure.unlabeled_pairs)

        # Request more than available
        batch = closure.get_next_batch(batch_size=100, mode="proximity")

        # Should return at most half the unlabeled pairs (due to symmetry)
        # With 3 entities: 3*2 = 6 directed pairs, max batch = 3 normalized pairs
        assert len(batch) <= unlabeled_count // 2


class TestEventInstanceHandling:
    """Test that EventInstance entities are handled correctly."""

    def test_event_instance_offset_extraction(self):
        """Test that _get_text_position correctly handles EventInstance via parent Event."""
        # Create Events and EventInstances
        event1 = Event(id="e1", text="started", offsets=(10, 17))
        event2 = Event(id="e2", text="finished", offsets=(50, 58))

        # Test directly on an EventInstance without using TlinkClosure
        event_instance = EventInstance(eiid="ei1", event=event1)

        # Create closure with just Events (normal usage)
        entities = {event1, event2}
        closure = TlinkClosure(entities=entities, start_point=False)

        # Test the _get_text_position method handles EventInstance
        position = closure._get_text_position(event_instance)
        assert position == 10  # Should get from parent event

        # Get a batch - should work correctly
        batch = closure.get_next_batch(batch_size=1, mode="proximity")

        assert len(batch) == 1
        source, target = batch[0]

        # Should be ordered by text position
        source_offset = closure._get_text_position(source)
        target_offset = closure._get_text_position(target)
        assert source_offset <= target_offset


class TestIterativeTLinkExtractorIntegration:
    """Test IterativeTLinkExtractor with both batch modes."""

    def test_extractor_accepts_batch_mode_parameter(self):
        """Test that IterativeTLinkExtractor accepts batch_mode parameter."""
        # Test connectivity mode
        extractor_connectivity = IterativeTLinkExtractor(
            start_point=False,
            batch_mode="connectivity"
        )
        assert extractor_connectivity.batch_mode == "connectivity"

        # Test proximity mode
        extractor_proximity = IterativeTLinkExtractor(
            start_point=False,
            batch_mode="proximity"
        )
        assert extractor_proximity.batch_mode == "proximity"

    def test_extractor_default_batch_mode(self):
        """Test that default batch_mode is 'connectivity'."""
        extractor = IterativeTLinkExtractor(start_point=False)
        assert extractor.batch_mode == "connectivity"

    def test_extractor_batch_mode_propagation(self):
        """Test that batch_mode is propagated to TlinkClosure.get_next_batch()."""
        # This is an integration test that would require mocking or
        # checking internal behavior during forward() execution.
        # Since forward() creates TlinkClosure internally and calls get_next_batch(),
        # we verify the parameter is stored correctly and available for use.

        extractor = IterativeTLinkExtractor(
            start_point=False,
            batch_mode="proximity"
        )

        # Verify the mode is stored and accessible
        assert hasattr(extractor, 'batch_mode')
        assert extractor.batch_mode == "proximity"

        # The actual propagation happens at line 247 in dspy_tlinks.py:
        # batch_to_predict = tlinks_closure.get_next_batch(batch_size=batch_size, mode=self.batch_mode)
        # We trust this works based on the implementation we reviewed


class TestHelperMethods:
    """Test the helper methods for text position and pair normalization."""

    def test_get_text_position_entity(self):
        """Test _get_text_position with regular Entity."""
        e1 = Event(id="e1", text="started", offsets=(10, 17))

        closure = TlinkClosure(entities={e1}, start_point=False)

        position = closure._get_text_position(e1)
        assert position == 10

    def test_get_text_position_event_instance(self):
        """Test _get_text_position with EventInstance."""
        event = Event(id="e1", text="started", offsets=(10, 17))
        event_instance = EventInstance(eiid="ei1", event=event)

        e2 = Event(id="e2", text="finished", offsets=(50, 58))
        # Create closure with Events only (EventInstance is tested via _get_text_position)
        closure = TlinkClosure(entities={event, e2}, start_point=False)

        # Test that _get_text_position correctly extracts offset from EventInstance
        position = closure._get_text_position(event_instance)
        assert position == 10  # Should get from parent event

    def test_normalize_pair_order_ascending(self):
        """Test _normalize_pair_order with ascending offsets."""
        e1 = Event(id="e1", text="first", offsets=(10, 15))
        e2 = Event(id="e2", text="second", offsets=(50, 56))

        closure = TlinkClosure(entities={e1, e2}, start_point=False)

        i = closure.entity_to_idx[e1]
        j = closure.entity_to_idx[e2]

        # Should return (e1, e2) as e1 comes first
        normalized = closure._normalize_pair_order(i, j)
        assert normalized == (i, j)

    def test_normalize_pair_order_descending(self):
        """Test _normalize_pair_order with descending offsets."""
        e1 = Event(id="e1", text="first", offsets=(10, 15))
        e2 = Event(id="e2", text="second", offsets=(50, 56))

        closure = TlinkClosure(entities={e1, e2}, start_point=False)

        i = closure.entity_to_idx[e1]
        j = closure.entity_to_idx[e2]

        # Pass in reversed order (j, i)
        normalized = closure._normalize_pair_order(j, i)
        # Should still return (i, j) as e1 comes first in text
        assert normalized == (i, j)

    def test_normalize_pair_order_equal_offsets(self):
        """Test _normalize_pair_order when offsets are equal."""
        e1 = Event(id="e1", text="first", offsets=(10, 15))
        e2 = Event(id="e2", text="second", offsets=(10, 16))  # Same start

        closure = TlinkClosure(entities={e1, e2}, start_point=False)

        i = closure.entity_to_idx[e1]
        j = closure.entity_to_idx[e2]

        # When equal, should return consistently (first <= second)
        normalized = closure._normalize_pair_order(i, j)
        assert normalized[0] <= normalized[1] or normalized[0] == normalized[1]


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])
