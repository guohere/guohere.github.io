/**
 * Privacy-friendly integrations for visitor analytics and comments/reactions.
 * Leave values empty ('') to disable an integration.
 */

export const GOATCOUNTER = {
  /**
   * GoatCounter site code ('guohere' -> https://guohere.goatcounter.com).
   * Tracks page views, referrers, and visitor country/location without cookies.
   */
  siteCode: 'guohere',
} as const;

export const GISCUS = {
  /** GitHub repository in owner/name format */
  repo: 'guohere/guohere.github.io',
  /** Repository GraphQL node ID */
  repoId: 'R_kgDORTbsuw',
  /** GitHub Discussions category ('Announcements' prevents unsolicited threads while allowing all reactions/comments) */
  category: 'Announcements',
  /** Discussion category GraphQL node ID */
  categoryId: 'DIC_kwDORTbsu84DMFEW',
} as const;
