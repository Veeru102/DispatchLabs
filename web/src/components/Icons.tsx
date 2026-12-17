/** The few icons the app uses, drawn on a 16-unit grid in the current text colour. */

type IconProps = { size?: number; title?: string }

function Svg({ size = 16, title, children }: IconProps & { children: React.ReactNode }): React.JSX.Element {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" aria-hidden={title ? undefined : true} role={title ? 'img' : undefined}>
      {title && <title>{title}</title>}
      {children}
    </svg>
  )
}

export function PlayIcon(p: IconProps): React.JSX.Element {
  return (
    <Svg {...p}>
      <path d="M5 3.2v9.6a.6.6 0 0 0 .92.5l7.3-4.8a.6.6 0 0 0 0-1L5.92 2.7A.6.6 0 0 0 5 3.2Z" />
    </Svg>
  )
}

export function PauseIcon(p: IconProps): React.JSX.Element {
  return (
    <Svg {...p}>
      <rect x="4" y="3" width="3" height="10" rx="1" />
      <rect x="9" y="3" width="3" height="10" rx="1" />
    </Svg>
  )
}

export function RestartIcon(p: IconProps): React.JSX.Element {
  return (
    <Svg {...p}>
      <path
        d="M8 2.5a5.5 5.5 0 1 1-5.2 3.7.75.75 0 1 1 1.42.48A4 4 0 1 0 8 4h-.94l1.22 1.22a.75.75 0 0 1-1.06 1.06l-2.5-2.5a.75.75 0 0 1 0-1.06l2.5-2.5a.75.75 0 1 1 1.06 1.06L7.06 2.5H8Z"
        fillRule="evenodd"
      />
    </Svg>
  )
}

export function SwapIcon(p: IconProps): React.JSX.Element {
  return (
    <Svg {...p}>
      <path d="M5 1.9 2.3 4.6a.75.75 0 0 0 1.06 1.06L4.25 4.8v7.45a.75.75 0 0 0 1.5 0V4.8l.89.89A.75.75 0 0 0 7.7 4.6L5 1.9Zm6 12.2 2.7-2.7a.75.75 0 1 0-1.06-1.06l-.89.89V3.75a.75.75 0 0 0-1.5 0v7.45l-.89-.89A.75.75 0 0 0 8.3 11.4l2.7 2.7Z" />
    </Svg>
  )
}

export function BackIcon(p: IconProps): React.JSX.Element {
  return (
    <Svg {...p}>
      <path d="M7.03 3.22a.75.75 0 0 1 0 1.06L4.06 7.25h8.69a.75.75 0 0 1 0 1.5H4.06l2.97 2.97a.75.75 0 1 1-1.06 1.06L1.72 8.53a.75.75 0 0 1 0-1.06l4.25-4.25a.75.75 0 0 1 1.06 0Z" />
    </Svg>
  )
}

/** DispatchLab's mark: two stops joined by a route. */
export function Logo({ size = 22 }: { size?: number }): React.JSX.Element {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">
      <rect width="24" height="24" rx="6" fill="#1a73e8" />
      <path d="M7 16.5c0-3.5 2.5-4 5-4.5s5-1 5-4.5" fill="none" stroke="#ffffff" strokeWidth="2" strokeLinecap="round" />
      <circle cx="7" cy="16.5" r="2.2" fill="#ffffff" />
      <circle cx="17" cy="7.5" r="2.2" fill="#ffffff" stroke="#1a73e8" strokeWidth="1.2" />
    </svg>
  )
}
