/** The marker key shown over the map, shared by Simulate and Compare. */

interface LegendProps {
  hasTraces?: boolean
  hasHotspots?: boolean
  isRoad?: boolean
  selectionOnly?: boolean
  className?: string
}

export function Legend({
  hasTraces = false,
  hasHotspots = false,
  isRoad = false,
  selectionOnly = false,
  className = '',
}: LegendProps): React.JSX.Element {
  return (
    <div className={`legend ${className}`.trim()}>
      <span className="legend-item">
        <i className="dot dot-idle" /> idle
      </span>
      <span className="legend-item">
        <i className="dot dot-pickup" /> to pickup
      </span>
      <span className="legend-item">
        <i className="dot dot-dropoff" /> delivering
      </span>
      <span className="legend-item">
        <i className="dot dot-batched" /> shared trip
      </span>
      <span className="legend-item">
        <i className="dot dot-waiting" /> waiting order
      </span>
      <span className="legend-item">
        <i className="dot dot-assigned" /> assigned, dasher on the way
      </span>
      <span className="legend-item">
        <i className="dot dot-delivered" /> just delivered
      </span>
      {hasTraces && (
        <span className="legend-item">
          <i className="dot dot-cell" /> searched H3 cells (select an order)
        </span>
      )}
      {hasHotspots && (
        <span className="legend-item">
          <i className="dot dot-hotspot" /> demand hotspots
        </span>
      )}
      {isRoad && <span className="legend-item legend-note">routes follow the road network</span>}
      {selectionOnly && (
        <span className="legend-item legend-note">click a dasher or order to see its route</span>
      )}
    </div>
  )
}
