<!-- Slide number in the same corner of every slide except the title one. -->
<template>
  <div
    v-if="$nav.currentPage > 1"
    style="position: absolute; right: 1.2rem; bottom: 0.6rem; font-size: 0.65rem; color: #8a8a8a"
  >
    {{ $nav.currentPage }} / {{ $nav.total }}
  </div>
</template>
