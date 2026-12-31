import React from 'react';

const ThTip: React.FC<{ label: string; tip: string }> = ({ label, tip }) => (
  <th
    title={tip}
    className="th-tip-cell"
  >
    {label}
    <span className="th-tip-icon">
      ℹ
    </span>
    <span className="th-tip-content">
      {tip}
      <style>{`
        th[title]:hover > span.th-tip-content {
          display: block !important;
        }
      `}</style>
    </span>
  </th>
);

export { ThTip };
