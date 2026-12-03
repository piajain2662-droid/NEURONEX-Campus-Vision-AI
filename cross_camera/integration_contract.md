
# Member 3 – Cross-Camera Deduplication and Occupancy Integration Contract

## 1. Responsibilities
- Global person identity management
- Cross-camera identity mapping
- Camera handoff support
- Zone entry and exit detection
- Occupancy management
- Occupancy validation

## 2. Tracking Input
Member 2 provides:
- track_id: Camera-local tracking ID
- bbox: Person bounding box (x1, y1, x2, y2)
- confidence: Detection confidence
- center: Bounding box centre (x, y)

Each camera must maintain its own PersonTracker instance.

## 3. Global Identity
CrossCameraDeduplicator maps:
(camera_id, track_id) -> global_person_id

A camera-local track ID must never be treated as a global identity.

Automatic visual re-identification requires appearance features and matching logic. It is not yet implemented.

## 4. Zone Management
ZoneManager processes tracked person centres against configured zone polygons.

Events:
- ENTRY
- EXIT

Event records include camera ID, zone ID, track ID, global ID when available, timestamp and confidence.

## 5. Occupancy
OccupancyManager maintains:
- Zone-wise entries
- Zone-wise exits
- Current occupancy
- Initial occupancy baseline

If initial occupancy is unknown, occupancy must remain UNKNOWN.

Formula:
Occupancy = Initial Occupancy + Entries - Exits

## 6. Validation
OccupancyValidator checks:
- Negative values
- Occupancy mismatch
- Invalid exit sequences
- Unknown initial occupancy

## 7. Integration Status
- YOLO detection: Existing implementation
- ByteTrack tracking: Member 2 implementation
- Global identity mapping: Implemented
- Zone event detection: Implemented
- Occupancy management: Implemented
- Occupancy validation: Implemented
- Automatic visual Re-ID: Pending
- Full video pipeline integration: Pending

## 8. Important Rule
Do not merge two camera tracks into one global identity without sufficient matching evidence.
