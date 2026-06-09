import streamlit as st


def _get_attendance_color(percentage: float) -> tuple:
    """Return (border_color, badge_bg, badge_text_color, label) based on attendance percentage."""
    if percentage >= 75:
        return "#22C55E", "#F0FDF4", "#15803d", "✅ Good"
    elif percentage >= 60:
        return "#F97316", "#FFF7ED", "#c2410c", "⚠️ Low"
    else:
        return "#EF4444", "#FEF2F2", "#b91c1c", "🔴 Critical"


def subject_card(name, code, section, stats=None, footer_callback=None):
    # Build the card container HTML with subject name, code, and section
    # border-left accent with rounded right corners only — avoids broken radius on single-sided borders

    # Compute attendance percentage if stats contain total + attended counts
    attendance_pct = None
    border_color = "#4F46E5"  # Default indigo border
    if stats and len(stats) >= 2:
        # Only calculate attendance if the stats labels are 'Total Classes' and 'Attended'
        if stats[0][1] == 'Total Classes' and stats[1][1] == 'Attended':
            try:
                total = int(stats[0][2])   
                attended = int(stats[1][2])  
                if total > 0:
                    attendance_pct = (attended / total) * 100
                    border_color, _, _, _ = _get_attendance_color(attendance_pct)
            except (ValueError, TypeError, IndexError):
                pass

    html = f"""
        <div style="background:white; border-left: 5px solid {border_color}; padding:20px 24px; border-radius: 0 16px 16px 0; border-top: 1px solid #e2e8f0; border-right: 1px solid #e2e8f0; border-bottom: 1px solid #e2e8f0; margin-bottom:16px;">
        <h3 style="margin:0 0 6px 0; color:#0F172A; font-size: 1.4rem;">{name}</h3>
        <p style="color:#64748b; margin:0 0 12px 0; font-size:0.9rem;">
            Code : <span style="background:#F1F0FF; color:#4F46E5; padding:2px 10px; border-radius:6px; font-weight:600;">{code}</span>
            &nbsp;|&nbsp; Section : <span style="font-weight:600; color:#0F172A;">{section}</span>
        </p>
        """

    if stats:
        # Wrap stat badges in a flex container
        html += """
        <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
        """
        # Alternate badge colors: indigo for odd, pink for even — readable and consistent
        badge_styles = [
            ("background:#F1F0FF; color:#4338ca;",),
            ("background:#FDF2F8; color:#9d174d;",),
            ("background:#F0FDF4; color:#15803d;",),
            ("background:#FFFBEB; color:#b45309;",),
        ]
        for i, (icon, label, value) in enumerate(stats):
            style = badge_styles[i % len(badge_styles)][0]
            html += f'<div style="{style} padding:5px 14px; border-radius:20px; font-size:0.85rem; font-weight:500;">{icon} <b>{value}</b> {label}</div>'

        # Attendance percentage badge — color-coded green/orange/red
        if attendance_pct is not None:
            _, badge_bg, badge_text, status_label = _get_attendance_color(attendance_pct)
            html += f'<div style="background:{badge_bg}; color:{badge_text}; padding:5px 14px; border-radius:20px; font-size:0.85rem; font-weight:600; margin-left:auto;">{status_label} &nbsp;{attendance_pct:.0f}%</div>'

        html += "</div>"

    html += "</div>"

    # Render the complete card HTML in Streamlit
    st.markdown(html, unsafe_allow_html=True)

    # If a footer callback is provided, render it below the card (e.g. action buttons)
    if footer_callback:
        footer_callback()